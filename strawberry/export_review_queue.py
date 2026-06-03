#!/usr/bin/env python3
"""Export a leaf-focused human review queue from flagged or escalated cases."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from artifact_paths import ImageArtifactPaths
from build_vllm_case_payload import load_quality_map
from case_artifact_utils import load_case_sidecars, load_leaf_artifacts, safe_float, selected_manifest_rows, top_leaf_anomaly, write_json, write_jsonl


HIGH_RISK_DEFAULT = "high,review_recommended"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-csv", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--leaf-quality-csv", type=Path, default=None)
    p.add_argument("--batch-id", default=None)
    p.add_argument("--image-id-filter", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--anomaly-threshold", type=float, default=0.35)
    p.add_argument("--high-risk-levels", default=HIGH_RISK_DEFAULT)
    return p


def _review_recommended_count(roi_assessments: List[Dict[str, object]]) -> int:
    return sum(1 for item in roi_assessments if bool(item.get("review_recommended")))


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quality_map = load_quality_map(args.leaf_quality_csv)
    high_risk = {x.strip() for x in args.high_risk_levels.split(",") if x.strip()}
    review_rows: List[Dict[str, object]] = []

    for row in selected_manifest_rows(args.manifest_csv, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit):
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        leaf = load_leaf_artifacts(paths)
        sidecars = load_case_sidecars(paths)
        quality_row = quality_map.get(row["image_id"], {})
        reasoning = sidecars.get("vllm_summary") or {}
        local_triage = reasoning.get("local_triage") or {}
        final_assessment = reasoning.get("final_assessment") or {}
        gpt54 = reasoning.get("gpt54_escalation") or {}
        top_anom = top_leaf_anomaly(leaf["anomaly_by_roi"])
        top_score = safe_float(top_anom.get("anomaly_score")) if top_anom else 0.0

        reasons: List[str] = []
        if top_score >= args.anomaly_threshold:
            reasons.append("top_leaf_anomaly")
        if quality_row.get("qc_flags"):
            reasons.append("qc_flagged")
        if str(local_triage.get("overall_risk") or "") in high_risk:
            reasons.append("high_risk_local_triage")
        if str(final_assessment.get("overall_risk") or "") in high_risk:
            reasons.append("high_risk_final_assessment")
        if bool(gpt54.get("requested")):
            reasons.append("gpt54_escalated")
        if _review_recommended_count(list(local_triage.get("roi_assessments") or [])) > 0:
            reasons.append("leaf_roi_review_recommended")
        if _review_recommended_count(list(final_assessment.get("roi_assessments") or [])) > 0:
            reasons.append("final_leaf_review_recommended")
        if not reasons:
            continue

        review_rows.append(
            {
                "image_id": row["image_id"],
                "image_path": row["image_path"],
                "qc_panel_path": str(reasoning.get("qc_panel_path") or ""),
                "review_reasons": "|".join(sorted(set(reasons))),
                "recommended_review_reason": reasons[0],
                "top_leaf_anomaly_score": round(top_score, 6),
                "top_leaf_roi_id": str(top_anom.get("roi_id") or "") if top_anom else "",
                "leaf_roi_count": len(leaf["roi_rows"]),
                "local_overall_risk": str(local_triage.get("overall_risk") or ""),
                "final_overall_risk": str(final_assessment.get("overall_risk") or ""),
                "gpt54_requested": bool(gpt54.get("requested")),
                "gpt54_called": bool(gpt54.get("called")),
                "qc_flags": quality_row.get("qc_flags", ""),
                "evidence_summary": str(final_assessment.get("diagnostic_summary") or local_triage.get("summary") or ""),
            }
        )

    review_rows.sort(
        key=lambda item: (
            len(str(item["review_reasons"]).split("|")),
            float(item["top_leaf_anomaly_score"]),
            int(bool(item["gpt54_requested"])),
        ),
        reverse=True,
    )

    with (args.output_dir / "review_queue.csv").open("w", encoding="utf-8", newline="") as handle:
        if review_rows:
            writer = csv.DictWriter(handle, fieldnames=list(review_rows[0].keys()))
            writer.writeheader()
            writer.writerows(review_rows)
        else:
            handle.write("")
    write_jsonl(args.output_dir / "review_queue.jsonl", review_rows)
    write_json(args.output_dir / "review_panel_manifest.json", [{"image_id": row["image_id"], "qc_panel_path": row["qc_panel_path"]} for row in review_rows])
    summary = {
        "review_item_count": len(review_rows),
        "reason_counts": {reason: sum(reason in str(row["review_reasons"]).split("|") for row in review_rows) for reason in ["top_leaf_anomaly", "qc_flagged", "high_risk_local_triage", "high_risk_final_assessment", "gpt54_escalated", "leaf_roi_review_recommended", "final_leaf_review_recommended"]},
        "review_queue_csv": str(args.output_dir / "review_queue.csv"),
    }
    write_json(args.output_dir / "review_queue_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
