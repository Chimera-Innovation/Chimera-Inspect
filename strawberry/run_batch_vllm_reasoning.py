#!/usr/bin/env python3
"""Batch wrapper for leaf-first local VLM triage with selective GPT-5.4 escalation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import yaml
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifact_paths import ImageArtifactPaths
from batch_utils import STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, normalize_manifest_row, read_manifest_rows, select_manifest_rows, set_stage_status, stage_dependency_ready, summarize_stage_status, write_json, write_manifest_rows
from leaf_roi_contract import build_leaf_roi_contract, choose_leaf_image_for_local_triage, choose_leaf_images_for_escalation
from reason.llava_client import build_llava_client
from reason.openai_responses_client import build_openai_responses_client
from vllm_schema import default_local_leaf_triage, gpt54_leaf_json_schema, local_leaf_triage_json_schema, validate_gpt54_leaf_response, validate_local_leaf_triage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--settings-yaml", type=Path, default=Path("/mnt/d/Chimera-Inspect/config/settings.yaml"))
    parser.add_argument("--use-source-image", action="store_true")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument("--contract-max-rois", type=int, default=12)
    return parser


def load_settings(path: Path) -> Dict[str, object]:
    if path.exists():
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {}


def _prompt_contract(contract: Dict[str, object], max_rois: int = 6) -> Dict[str, object]:
    rois = []
    for roi in list(contract.get("rois") or [])[:max_rois]:
        rois.append(
            {
                "roi_id": roi.get("roi_id"),
                "bbox_xyxy": roi.get("bbox_xyxy"),
                "anomaly_score": roi.get("anomaly_score"),
                "patch_count": roi.get("patch_count"),
                "feature_summary": roi.get("feature_summary"),
            }
        )
    return {
        "contract_version": contract.get("contract_version"),
        "image": contract.get("image"),
        "leaf_summary": contract.get("leaf_summary"),
        "qc": contract.get("qc"),
        "triage_targets": contract.get("triage_targets"),
        "rois": rois,
    }


def build_local_triage_prompt(contract: Dict[str, object], allowed_roi_ids: List[str]) -> str:
    schema = local_leaf_triage_json_schema()
    example = {
        "image_id": (contract.get("image") or {}).get("image_id", "example"),
        "overall_risk": "medium",
        "triage_confidence": 0.55,
        "needs_gpt54_escalation": True,
        "summary": "Subtle discoloration on ROI_001 and ROI_003. Escalation recommended.",
        "review_reasons": ["roi_texture_change", "low_confidence"],
        "roi_assessments": [
            {
                "roi_id": (allowed_roi_ids[0] if allowed_roi_ids else "ROI_001"),
                "status": "watch",
                "confidence": 0.6,
                "possible_issue": "chlorosis_like",
                "evidence_summary": "Yellowing along the edge and rough texture.",
                "review_recommended": True,
            }
        ],
        "uncertainty_notes": ["Lighting may hide mild mottling."],
    }
    prompt = f"""You are the local leaf triage model in a strawberry inspection pipeline.
Review the image and the structured leaf ROI evidence together. Return ONLY JSON.

Rules:
- Output must be a single JSON object, no extra text.
- "roi_assessments" MUST be a JSON array. If unsure, use an empty array.
- Use ONLY the provided ROI ids; do not invent or alter them.
- Stay evidence-bound and cautious.
- Focus on subtle leaf changes, not definitive disease diagnosis.
- Escalate when confidence is weak, evidence conflicts, or multiple ROIs look abnormal.

Valid ROI ids: {json.dumps(allowed_roi_ids, ensure_ascii=True)}

Leaf ROI contract excerpt:
{json.dumps(_prompt_contract(contract), ensure_ascii=True)}

Required JSON schema:
{json.dumps(schema, ensure_ascii=True)}

Example JSON output:
{json.dumps(example, ensure_ascii=True)}"""
    return prompt


def build_gpt54_prompt(contract: Dict[str, object], local_triage: Dict[str, object], trigger_reasons: List[str]) -> str:
    schema = gpt54_leaf_json_schema()
    return (
        "You are the selective GPT-5.4 leaf escalation reviewer. "
        "You are seeing only difficult leaf cases after a cheaper local VLM triage step. "
        "Use the image evidence, the strict leaf ROI contract, and the local triage summary. "
        "If web search is available, use it only when it materially improves cautious naming of likely stressors.\n\n"
        "Rules:\n"
        "- Do not claim a definitive disease diagnosis.\n"
        "- Explain what is visible, what is uncertain, and which ROIs deserve human review.\n"
        "- Keep candidate stressors broad when evidence is weak.\n"
        "- Only mention ROI ids that appear in the contract.\n\n"
        f"Escalation triggers: {json.dumps(trigger_reasons, ensure_ascii=True)}\n"
        f"Local triage summary: {json.dumps(local_triage, ensure_ascii=True)}\n"
        f"Leaf ROI contract excerpt: {json.dumps(_prompt_contract(contract), ensure_ascii=True)}\n\n"
        f"Required JSON schema:\n{json.dumps(schema, ensure_ascii=True)}"
    )


def compute_escalation_reasons(contract: Dict[str, object], local_triage: Dict[str, object], settings: Dict[str, object]) -> List[str]:
    reasons: List[str] = []
    triage_confidence = float(local_triage.get("triage_confidence", 0.0) or 0.0)
    confidence_threshold = float(settings.get("leaf_triage_escalation_confidence_threshold", 0.82))
    anomaly_threshold = float(settings.get("leaf_triage_anomaly_threshold", 0.35))
    overall_risk = str(local_triage.get("overall_risk") or "")
    if triage_confidence < confidence_threshold:
        reasons.append("low_local_confidence")
    if bool(local_triage.get("needs_gpt54_escalation")):
        reasons.append("local_vlm_requested_escalation")
    if overall_risk in {"high", "review_recommended"}:
        reasons.append("high_risk_local_triage")
    top_anomaly = float(((contract.get("leaf_summary") or {}).get("top_leaf_anomaly_score") or 0.0))
    if top_anomaly >= anomaly_threshold:
        reasons.append("top_leaf_anomaly")
    if list((contract.get("qc") or {}).get("qc_flags") or []):
        reasons.append("qc_flagged")
    roi_assessments = list(local_triage.get("roi_assessments") or [])
    if any(bool(item.get("review_recommended")) for item in roi_assessments):
        reasons.append("roi_review_recommended")
    return sorted(set(reasons))


def local_triage_from_mock(contract: Dict[str, object]) -> Dict[str, object]:
    response = default_local_leaf_triage(str(((contract.get("image") or {}).get("image_id")) or ""))
    response["summary"] = "Mock local leaf triage response."
    response["review_reasons"] = ["mock_mode"]
    response["roi_assessments"] = [
        {
            "roi_id": roi.get("roi_id"),
            "status": "uncertain",
            "confidence": 0.0,
            "possible_issue": "needs_review",
            "evidence_summary": "Mock mode is enabled.",
            "review_recommended": True,
        }
        for roi in list(contract.get("rois") or [])[: min(3, len(list(contract.get("rois") or [])))]
    ]
    return response


def local_to_final(local_triage: Dict[str, object]) -> Dict[str, object]:
    return {
        "image_id": local_triage.get("image_id"),
        "overall_risk": local_triage.get("overall_risk", "review_recommended"),
        "diagnostic_summary": local_triage.get("summary", "Review recommended."),
        "candidate_stressors": sorted(set(local_triage.get("review_reasons") or [])),
        "internet_lookup_used": False,
        "roi_assessments": list(local_triage.get("roi_assessments") or []),
        "recommended_action": "Review recommended." if local_triage.get("needs_gpt54_escalation") else "Proceed with local triage result.",
        "uncertainty_notes": list(local_triage.get("uncertainty_notes") or []),
    }


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected = select_manifest_rows(rows, stage="vllm", batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit, retry_failed=args.retry_failed, skip_complete=args.skip_complete)
    settings = load_settings(args.settings_yaml)
    local_client = build_llava_client(settings)
    gpt_client = build_openai_responses_client(settings)
    gpt_enabled = bool(settings.get("gpt54_escalation_enabled", False))
    gpt_max_images = int(settings.get("gpt54_max_images", 4))

    attempted = 0
    progress = tqdm(selected, desc="Leaf triage", unit="img", dynamic_ncols=True)
    for row in progress:
        attempted += 1
        progress.set_postfix_str(row["image_id"][:24])
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        paths.ensure()
        if not stage_dependency_ready(row, "vllm"):
            set_stage_status(row, "vllm", STATUS_SKIPPED, last_error="no_upstream_artifacts")
            continue

        contract = build_leaf_roi_contract(row, paths, max_rois=args.contract_max_rois)
        contract_path = paths.vllm_dir / "leaf_roi_contract.json"
        write_json(contract_path, contract)
        roi_ids = [str(item.get("roi_id") or "") for item in list(contract.get("rois") or [])]

        local_image_path = row["image_path"] if args.use_source_image else choose_leaf_image_for_local_triage(contract)
        local_prompt = build_local_triage_prompt(contract, roi_ids)
        local_result = local_client.analyze_region(image_path=local_image_path, prompt=local_prompt)
        if bool(settings.get("local_vlm_mock_mode", False)) or (local_result.raw_json or {}).get("mode") == "mock":
            local_response = local_triage_from_mock(contract)
            local_errors: List[str] = []
        else:
            local_response, local_errors = validate_local_leaf_triage(local_result.raw_json, row["image_id"], roi_ids)

        local_payload = {
            "image_id": row["image_id"],
            "image_path": local_image_path,
            "called": bool(local_result.called),
            "response": local_response,
            "validation_errors": local_errors,
            "prompt": local_prompt,
            "raw_json": local_result.raw_json,
        }
        write_json(paths.vllm_dir / "local_triage.json", local_payload)

        if not local_result.called and not bool(settings.get("local_vlm_mock_mode", False)):
            write_json(paths.summary_path("vllm"), local_payload)
            set_stage_status(row, "vllm", STATUS_FAILED, last_error=json.dumps(local_result.raw_json)[:500], increment_error=True)
            continue

        warning_errors = list(local_errors or [])
        if warning_errors:
            local_payload["validation_warnings"] = warning_errors

        escalation_reasons = compute_escalation_reasons(contract, local_response, settings)
        if warning_errors:
            escalation_reasons.append("local_schema_warning")
        gpt_summary: Dict[str, object] = {
            "requested": bool(escalation_reasons),
            "enabled": gpt_enabled,
            "called": False,
            "trigger_reasons": escalation_reasons,
            "response": {},
            "validation_errors": [],
            "sources": [],
            "raw_json": {},
        }
        final_assessment = local_to_final(local_response)

        if escalation_reasons and gpt_enabled:
            gpt_prompt = build_gpt54_prompt(contract, local_response, escalation_reasons)
            escalation_images = choose_leaf_images_for_escalation(contract, max_images=gpt_max_images)
            try:
                gpt_result = gpt_client.analyze_leaf_case(
                    prompt=gpt_prompt,
                    image_paths=escalation_images,
                    json_schema=gpt54_leaf_json_schema(),
                    system_prompt="Review leaf anomalies cautiously and escalate only what needs human attention.",
                )
                gpt_response, gpt_errors = validate_gpt54_leaf_response(gpt_result.get("response"), row["image_id"], roi_ids)
                gpt_summary = {
                    "requested": True,
                    "enabled": True,
                    "called": bool(gpt_result.get("called")),
                    "trigger_reasons": escalation_reasons,
                    "image_paths": escalation_images,
                    "response": gpt_response,
                    "validation_errors": gpt_errors,
                    "sources": list(gpt_result.get("sources") or []),
                    "raw_json": gpt_result.get("raw_json") or {},
                }
                if not gpt_errors:
                    final_assessment = gpt_response
            except Exception as exc:
                gpt_summary = {
                    "requested": True,
                    "enabled": True,
                    "called": False,
                    "trigger_reasons": escalation_reasons,
                    "response": {},
                    "validation_errors": [f"gpt54_error:{exc}"],
                    "sources": [],
                    "raw_json": {"error": str(exc)},
                }
        write_json(paths.vllm_dir / "gpt54_escalation.json", gpt_summary)

        summary = {
            "image_id": row["image_id"],
            "contract_version": contract.get("contract_version"),
            "leaf_contract_path": str(contract_path),
            "qc_panel_path": str(((contract.get("qc") or {}).get("qc_panel_path")) or ""),
            "local_triage": local_response,
            "local_triage_warnings": warning_errors,
            "gpt54_escalation": gpt_summary,
            "final_assessment": final_assessment,
            "overall_risk": final_assessment.get("overall_risk", local_response.get("overall_risk", "review_recommended")),
            "review_reasons": sorted(set(list(local_response.get("review_reasons") or []) + list(gpt_summary.get("trigger_reasons") or []))),
        }
        write_json(paths.vllm_dir / "reasoning.json", summary)
        write_json(paths.summary_path("vllm"), summary)
        set_stage_status(row, "vllm", STATUS_COMPLETE)

    progress.close()
    write_manifest_rows(args.manifest_csv, rows)
    report = {"stage": "vllm", "attempted": attempted, "selected": len(selected), "status_counts": summarize_stage_status(rows, "vllm")}
    write_json(args.output_root / "reports" / "run_batch_vllm_reasoning_summary.json", report)
    print(report)


if __name__ == "__main__":
    main()


