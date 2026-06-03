"""ChatGPT escalation runner for a case."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from reason.openai_responses_client import build_openai_responses_client
from strawberry.vllm_schema import gpt54_leaf_json_schema, validate_gpt54_leaf_response
from strawberry.services.case_store import load_case_json, save_case_json
from strawberry.services.process_single_image import load_settings


def _rgb_inspection_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "visual_summary",
            "bed_observations",
            "plant_observations",
            "inspection_zones",
            "overall_priority",
            "farmer_facing_summary",
            "do_not_overclaim_notes",
        ],
        "properties": {
            "visual_summary": {"type": "string"},
            "bed_observations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "bed_id",
                        "location_description",
                        "visible_condition",
                        "possible_issue",
                        "root_zone_flag",
                        "inspection_priority",
                        "human_verification_needed",
                    ],
                    "properties": {
                        "bed_id": {"type": "string"},
                        "location_description": {"type": "string"},
                        "visible_condition": {"type": "string"},
                        "possible_issue": {"type": "string"},
                        "root_zone_flag": {
                            "type": "string",
                            "enum": ["none", "small_growth_lag_candidate", "root_rot_suspect"],
                        },
                        "inspection_priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "human_verification_needed": {"type": "string"},
                    },
                },
            },
            "plant_observations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "plant_id",
                        "bed_id",
                        "location_description",
                        "appears_smaller_than_neighbors",
                        "visible_discoloration_or_wilting",
                        "brown_or_dead_crown_material",
                        "classification",
                        "reason",
                        "confidence",
                        "operator_question",
                    ],
                    "properties": {
                        "plant_id": {"type": "string"},
                        "bed_id": {"type": "string"},
                        "location_description": {"type": "string"},
                        "appears_smaller_than_neighbors": {"type": "boolean"},
                        "visible_discoloration_or_wilting": {"type": "boolean"},
                        "brown_or_dead_crown_material": {"type": "boolean"},
                        "classification": {
                            "type": "string",
                            "enum": ["normal", "small_growth_lag_candidate", "root_rot_suspect"],
                        },
                        "reason": {"type": "string"},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "operator_question": {"type": "string"},
                    },
                },
            },
            "inspection_zones": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "zone_id",
                        "location_description",
                        "reason_for_flag",
                        "recommended_action",
                        "confidence",
                        "operator_question",
                    ],
                    "properties": {
                        "zone_id": {"type": "string"},
                        "location_description": {"type": "string"},
                        "reason_for_flag": {"type": "string"},
                        "recommended_action": {"type": "string"},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "operator_question": {"type": "string"},
                    },
                },
            },
            "overall_priority": {"type": "string", "enum": ["low", "medium", "high"]},
            "farmer_facing_summary": {"type": "string"},
            "do_not_overclaim_notes": {"type": "string"},
        },
    }


def run_chatgpt_prompt(case_dir: Path, prompt: str) -> Tuple[Dict[str, Any], List[str]]:
    settings = load_settings()
    if not bool(settings.get("gpt54_escalation_enabled", False)):
        raise RuntimeError("GPT-5.4 escalation is disabled in settings.yaml")

    client = build_openai_responses_client(settings)
    if client.config.mock_mode:
        raise RuntimeError("GPT-5.4 mock_mode is enabled; disable it for real prompts.")

    case_json = load_case_json(case_dir)
    source_path = str(case_json.get("source", {}).get("image_path", ""))
    roi_ids = [str(row.get("roi_id")) for row in case_json.get("leaf", {}).get("rois", []) if row.get("roi_id")]
    rgb = case_json.get("rgb", {}) if isinstance(case_json.get("rgb"), dict) else {}

    if rgb:
        response = client.analyze_leaf_case(
            prompt=(
                "You are helping review a low-altitude RGB drone image of a strawberry field.\n\n"
                "Your job is to describe visible, confirmable field conditions only.\n\n"
                "Do not diagnose disease. Do not infer invisible plant stress. Do not use "
                "multispectral assumptions. Only use what is visible in the RGB image.\n\n"
                "Look for strawberry bed rows / black plastic mulch, individual strawberry crowns "
                "or plant clusters, missing plants or planting gaps, weak/small/sparse crowns, "
                "plants smaller than neighboring plants, visible discoloration, yellowing, browning, "
                "wilting, collapsed leaves, brown/dead crown areas, weed pressure between rows, "
                "uneven canopy density, and areas that should be inspected first.\n\n"
                "Important root-zone rule: Do not say root rot as a confirmed diagnosis. Only flag "
                "root_rot_suspect or possible root-zone issue when BOTH are visible: the plant/crown "
                "appears smaller than neighboring plants on the same bed, and it also shows visible "
                "discoloration, browning, wilting, collapse, or dead-looking crown material. If the "
                "plant is only smaller than neighbors but still appears green, classify it as "
                "small_growth_lag_candidate.\n\n"
                f"Operator prompt:\n{prompt}\n\n"
                f"Computed RGB evidence:\n{rgb.get('farmer_summary', '')}"
            ),
            image_paths=[source_path],
            json_schema=_rgb_inspection_schema(),
            system_prompt=(
                "You are an agronomy field-inspection assistant for low-altitude RGB strawberry "
                "drone imagery. Your job is operator-assisted visual understanding, not automatic "
                "diagnosis. Return structured visual observations for human confirmation."
            ),
        )
        payload = response.get("response") or {}
        normalized = {
            "diagnostic_summary": payload.get("visual_summary", ""),
            "recommended_action": payload.get("farmer_facing_summary", ""),
            "overall_risk": payload.get("overall_priority", ""),
            "inspection_reasons": payload.get("inspection_zones", []),
            "uncertainty_notes": [payload.get("do_not_overclaim_notes", "")],
        }
        record = {
            "prompt": prompt,
            "called": response.get("called", False),
            "response": payload,
            "normalized": normalized,
            "raw_json": response.get("raw_json"),
            "sources": response.get("sources", []),
            "errors": [],
        }
        case_json.setdefault("vllm", {})
        case_json["vllm"]["gpt54"] = record
        save_case_json(case_dir, case_json)
        return record, []

    response = client.analyze_leaf_case(
        prompt=prompt,
        image_paths=[source_path],
        json_schema=gpt54_leaf_json_schema(),
        system_prompt="You are an agronomy assistant reviewing strawberry leaf evidence.",
    )

    normalized, errors = validate_gpt54_leaf_response(response.get("response"), Path(source_path).stem, roi_ids=roi_ids)
    record = {
        "prompt": prompt,
        "called": response.get("called", False),
        "response": response.get("response"),
        "normalized": normalized,
        "raw_json": response.get("raw_json"),
        "sources": response.get("sources", []),
        "errors": errors,
    }

    case_json.setdefault("vllm", {})
    case_json["vllm"]["gpt54"] = record
    save_case_json(case_dir, case_json)
    return record, errors
