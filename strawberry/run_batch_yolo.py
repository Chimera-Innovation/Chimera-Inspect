#!/usr/bin/env python3
"""Batch wrapper for per-image YOLO fruit prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from artifact_paths import ImageArtifactPaths
from batch_utils import STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, normalize_manifest_row, parse_label_counts, read_manifest_rows, run_logged_command, select_manifest_rows, set_stage_status, stage_dependency_ready, summarize_stage_status, write_json, write_manifest_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-yaml", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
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
    selected = select_manifest_rows(rows, stage="yolo", batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit, retry_failed=args.retry_failed, skip_complete=args.skip_complete)

    attempted = 0
    progress = tqdm(selected, desc="YOLO", unit="img", dynamic_ncols=True)
    for row in progress:
        attempted += 1
        progress.set_postfix_str(row["image_id"][:24])
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        paths.ensure()
        paths.write_source_reference(Path(row["image_path"]))
        if not stage_dependency_ready(row, "yolo"):
            set_stage_status(row, "yolo", STATUS_SKIPPED, last_error="dependency_not_ready")
            continue

        command = [
            "python3", str(Path(__file__).with_name("predict_yolo_fruit.py")),
            "--model", args.model,
            "--source", row["image_path"],
            "--project", str(paths.yolo_dir),
            "--name", "predict",
            "--device", args.device,
            "--imgsz", str(args.imgsz),
            "--conf", str(args.conf),
            "--iou", str(args.iou),
            "--max-det", str(args.max_det),
            "--exist-ok",
        ]
        if args.dataset_yaml:
            command.extend(["--dataset-yaml", str(args.dataset_yaml)])
        if args.save_overlays:
            command.append("--save-overlays")

        result = run_logged_command(command, paths.log_path("yolo"), cwd=Path(__file__).parent)
        if result.returncode != 0:
            set_stage_status(row, "yolo", STATUS_FAILED, last_error=f"predict_failed:{result.returncode}", increment_error=True)
            continue

        label_path = paths.yolo_dir / "predict" / "labels" / f"{Path(row['image_name']).stem}.txt"
        summary = {
            "image_id": row["image_id"],
            "image_path": row["image_path"],
            "label_path": str(label_path) if label_path.exists() else "",
            "class_id_counts": parse_label_counts(label_path),
            "save_dir": str(paths.yolo_dir / "predict"),
        }
        write_json(paths.summary_path("yolo"), summary)
        set_stage_status(row, "yolo", STATUS_COMPLETE)

    progress.close()
    write_manifest_rows(args.manifest_csv, rows)
    report = {"stage": "yolo", "attempted": attempted, "selected": len(selected), "status_counts": summarize_stage_status(rows, "yolo")}
    write_json(args.output_root / "reports" / "run_batch_yolo_summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
