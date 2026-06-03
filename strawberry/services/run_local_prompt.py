"""Local Ollama prompt runner for a case."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from reason.llava_client import build_llava_client
from strawberry.vllm_schema import validate_local_leaf_triage
from strawberry.services.case_store import load_case_json, save_case_json
from strawberry.services.process_single_image import load_settings


def run_local_prompt(case_dir: Path, prompt: str) -> Tuple[Dict[str, Any], List[str]]:
    settings = load_settings()
    case_json = load_case_json(case_dir)
    source_path = Path(case_json.get("source", {}).get("image_path", ""))
    roi_ids = [str(row.get("roi_id")) for row in case_json.get("leaf", {}).get("rois", []) if row.get("roi_id")]

    client = build_llava_client(settings)
    if client.config.mock_mode:
        raise RuntimeError("Local VLM mock_mode is enabled; disable it for real prompts.")

    rgb = case_json.get("rgb", {}) if isinstance(case_json.get("rgb"), dict) else {}
    if rgb:
        rgb_prompt = (
            "Return ONLY JSON with keys: summary, overall_risk, triage_confidence, "
            "inspection_reasons, recommended_first_action. This is RGB-only strawberry "
            "field inspection prioritization, not disease diagnosis.\n\n"
            f"Operator prompt:\n{prompt}\n\n"
            f"Computed RGB evidence:\n{rgb.get('farmer_summary', '')}"
        )
        result = client.analyze_region(str(source_path), rgb_prompt)
        payload = result.raw_json or {}
        record = {
            "prompt": prompt,
            "called": result.called,
            "visual_summary": result.visual_summary or payload.get("summary"),
            "issue_categories": result.issue_categories,
            "raw_json": payload,
            "normalized": {
                "summary": payload.get("summary") or result.visual_summary or "",
                "overall_risk": payload.get("overall_risk", ""),
                "triage_confidence": payload.get("triage_confidence", 0.0),
                "inspection_reasons": payload.get("inspection_reasons", []),
                "recommended_first_action": payload.get("recommended_first_action", ""),
            },
            "errors": [],
        }
        case_json.setdefault("vllm", {})
        case_json["vllm"].setdefault("local_prompts", []).append(record)
        save_case_json(case_dir, case_json)
        return record, []

    result = client.analyze_region(str(source_path), prompt)
    payload = result.raw_json or {}
    normalized, errors = validate_local_leaf_triage(payload, source_path.stem, roi_ids=roi_ids)

    record = {
        "prompt": prompt,
        "called": result.called,
        "visual_summary": result.visual_summary,
        "issue_categories": result.issue_categories,
        "raw_json": payload,
        "normalized": normalized,
        "errors": errors,
    }

    case_json.setdefault("vllm", {})
    case_json["vllm"].setdefault("local_prompts", []).append(record)
    save_case_json(case_dir, case_json)
    return record, errors
