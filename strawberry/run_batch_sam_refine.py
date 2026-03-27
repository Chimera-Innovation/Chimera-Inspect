#!/usr/bin/env python3
"""Batch wrapper for per-image SAM refinement."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from artifact_paths import ImageArtifactPaths
from batch_utils import STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, link_or_copy, normalize_manifest_row, read_json, read_manifest_rows, run_logged_command, select_manifest_rows, set_stage_status, stage_dependency_ready, summarize_stage_status, write_json, write_manifest_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-type", default="vit_t")
    parser.add_argument("--checkpoint-path", default="")
    parser.add_argument("--min-mask-area", type=int, default=24)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected = select_manifest_rows(rows, stage="sam", batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit, retry_failed=args.retry_failed, skip_complete=args.skip_complete)

    attempted = 0
    progress = tqdm(selected, desc="SAM", unit="img", dynamic_ncols=True)
    for row in progress:
        attempted += 1
        progress.set_postfix_str(row["image_id"][:24])
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        paths.ensure()
        if not stage_dependency_ready(row, "sam"):
            set_stage_status(row, "sam", STATUS_SKIPPED, last_error="yolo_not_complete")
            continue

        label_path = paths.yolo_dir / "predict" / "labels" / f"{Path(row['image_name']).stem}.txt"
        if not label_path.exists() or not label_path.read_text(encoding="utf-8").strip():
            write_json(paths.summary_path("sam"), {"image_id": row["image_id"], "status": "complete", "reason": "no_yolo_detections"})
            set_stage_status(row, "sam", STATUS_COMPLETE)
            continue

        input_image_dir = paths.sam_dir / "inputs" / "images"
        input_label_dir = paths.sam_dir / "inputs" / "labels"
        link_or_copy(Path(row["image_path"]), input_image_dir / row["image_name"])
        link_or_copy(label_path, input_label_dir / label_path.name)

        command = [
            "python3", str(Path(__file__).with_name("refine_yolo_boxes_with_sam.py")),
            "--image-dir", str(input_image_dir),
            "--labels-dir", str(input_label_dir),
            "--output-dir", str(paths.sam_dir / "run"),
            "--device", args.device,
            "--model-type", args.model_type,
            "--min-mask-area", str(args.min_mask_area),
        ]
        if args.checkpoint_path:
            command.extend(["--checkpoint-path", args.checkpoint_path])
        if args.save_overlays:
            command.append("--save-overlays")

        result = run_logged_command(command, paths.log_path("sam"), cwd=Path(__file__).parent)
        if result.returncode != 0:
            set_stage_status(row, "sam", STATUS_FAILED, last_error=f"sam_failed:{result.returncode}", increment_error=True)
            continue

        report_path = paths.sam_dir / "run" / "sam_refine_report.json"
        report = read_json(report_path, default={}) or {}
        summary = {"image_id": row["image_id"], "report_json": str(report_path) if report_path.exists() else "", "refined_instances": int(report.get("refined_instances", 0) or 0), "output_dir": str(paths.sam_dir / "run")}
        write_json(paths.summary_path("sam"), summary)
        set_stage_status(row, "sam", STATUS_COMPLETE)

    progress.close()
    write_manifest_rows(args.manifest_csv, rows)
    report = {"stage": "sam", "attempted": attempted, "selected": len(selected), "status_counts": summarize_stage_status(rows, "sam")}
    write_json(args.output_root / "reports" / "run_batch_sam_refine_summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
