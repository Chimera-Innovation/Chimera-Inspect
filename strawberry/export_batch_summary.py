#!/usr/bin/env python3
"""Export image-level and stage-level summaries from a batch manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from artifact_paths import ImageArtifactPaths
from batch_utils import normalize_manifest_row, read_manifest_rows, summarize_all_status, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--artifact-root", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = args.artifact_root or args.output_dir.parent

    image_summary_rows: List[Dict[str, str]] = []
    for row in rows:
        paths = ImageArtifactPaths(artifact_root, row["image_id"], row["image_name"])
        image_summary_rows.append({
            "image_id": row["image_id"],
            "image_path": row["image_path"],
            "batch_id": row["batch_id"],
            "status_overall": row["status_overall"],
            "yolo_status": row["yolo_status"],
            "sam_status": row["sam_status"],
            "leaf_status": row["leaf_status"],
            "dino_status": row["dino_status"],
            "vllm_status": row["vllm_status"],
            "qc_status": row["qc_status"],
            "error_count": row["error_count"],
            "last_error": row["last_error"],
            "qc_image_path": str(paths.qc_dir / "panel" / f"{Path(row['image_name']).stem}_qc.png"),
        })

    image_csv = args.output_dir / "image_level_summary.csv"
    if image_summary_rows:
        with image_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(image_summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(image_summary_rows)

    failed_rows = [row for row in image_summary_rows if row["status_overall"] == "failed"]
    top_risk = sorted(image_summary_rows, key=lambda row: (int(row["error_count"] or "0"), row["status_overall"] == "failed"), reverse=True)[:25]
    stage_summary = summarize_all_status(rows)
    stage_summary.update({"image_level_csv": str(image_csv), "issue_count": len(failed_rows), "top_risk_images": top_risk, "qc_ready_index": str(args.output_dir / "qc_ready_index.csv")})
    write_json(args.output_dir / "stage_summary.json", stage_summary)

    qc_ready_rows = [row for row in image_summary_rows if row["qc_status"] == "complete"]
    qc_ready_csv = args.output_dir / "qc_ready_index.csv"
    if qc_ready_rows:
        with qc_ready_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(qc_ready_rows[0].keys()))
            writer.writeheader()
            writer.writerows(qc_ready_rows)

    print({"image_csv": str(image_csv), "stage_summary_json": str(args.output_dir / "stage_summary.json"), "qc_ready_csv": str(qc_ready_csv)})


if __name__ == "__main__":
    main()
