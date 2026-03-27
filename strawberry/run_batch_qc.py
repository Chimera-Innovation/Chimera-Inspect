#!/usr/bin/env python3
"""Batch wrapper for per-image QC panel generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from artifact_paths import ImageArtifactPaths
from batch_utils import STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, link_or_copy, normalize_manifest_row, read_manifest_rows, run_logged_command, select_manifest_rows, set_stage_status, stage_dependency_ready, summarize_stage_status, write_json, write_manifest_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--yolo-dataset-yaml", type=Path, default=None)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--font-scale", type=float, default=0.5)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected = select_manifest_rows(rows, stage="qc", batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit, retry_failed=args.retry_failed, skip_complete=args.skip_complete)

    attempted = 0
    progress = tqdm(selected, desc="QC", unit="img", dynamic_ncols=True)
    for row in progress:
        attempted += 1
        progress.set_postfix_str(row["image_id"][:24])
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        paths.ensure()
        if not stage_dependency_ready(row, "qc"):
            set_stage_status(row, "qc", STATUS_SKIPPED, last_error="dependency_not_ready")
            continue

        single_source_dir = paths.qc_dir / "inputs" / "images"
        link_or_copy(Path(row["image_path"]), single_source_dir / row["image_name"])

        command = [
            "python3", str(Path(__file__).with_name("visualize_qc_report.py")),
            "--source-image-dir", str(single_source_dir),
            "--output-dir", str(paths.qc_dir / "panel"),
            "--font-scale", str(args.font_scale),
            "--image-id-filter", Path(row["image_name"]).stem,
        ]
        yolo_labels_dir = paths.yolo_dir / "predict" / "labels"
        if yolo_labels_dir.exists():
            command.extend(["--yolo-labels-dir", str(yolo_labels_dir)])
        if args.yolo_dataset_yaml:
            command.extend(["--yolo-dataset-yaml", str(args.yolo_dataset_yaml)])
        sam_manifest = paths.sam_dir / "run" / "sam_refined_manifest.json"
        if sam_manifest.exists():
            command.extend(["--sam-manifest", str(sam_manifest)])
        leaf_roi_manifest = paths.leaf_dir / "export" / "leaf_roi_manifest.csv"
        if leaf_roi_manifest.exists():
            command.extend(["--leaf-roi-manifest", str(leaf_roi_manifest)])
        leaf_features = paths.leaf_dir / "features" / "leaf_sign_features.csv"
        if leaf_features.exists():
            command.extend(["--leaf-features", str(leaf_features)])
        patch_manifest = paths.leaf_dir / "patches" / "leaf_patch_candidates.csv"
        if patch_manifest.exists():
            command.extend(["--leaf-patch-manifest", str(patch_manifest)])
        leaf_anomaly = paths.dino_dir / "leaf_sign" / "leaf_sign_anomaly_scores.json"
        if leaf_anomaly.exists():
            command.extend(["--leaf-anomaly", str(leaf_anomaly)])
        fruit_dino = paths.dino_dir / "fruit_manifest" / "dinov2_roi_manifest.csv"
        if fruit_dino.exists():
            command.extend(["--fruit-dino-predictions", str(fruit_dino)])
        if args.save_overlays:
            command.append("--save-overlays")

        result = run_logged_command(command, paths.log_path("qc"), cwd=Path(__file__).parent)
        if result.returncode != 0:
            set_stage_status(row, "qc", STATUS_FAILED, last_error=f"qc_failed:{result.returncode}", increment_error=True)
            continue

        qc_image_path = paths.qc_dir / "panel" / f"{Path(row['image_name']).stem}_qc.png"
        summary = {"image_id": row["image_id"], "qc_image_path": str(qc_image_path) if qc_image_path.exists() else "", "qc_summary_csv": str(paths.qc_dir / "panel" / "qc_summary.csv")}
        write_json(paths.summary_path("qc"), summary)
        set_stage_status(row, "qc", STATUS_COMPLETE)

    progress.close()
    write_manifest_rows(args.manifest_csv, rows)
    report = {"stage": "qc", "attempted": attempted, "selected": len(selected), "status_counts": summarize_stage_status(rows, "qc")}
    write_json(args.output_root / "reports" / "run_batch_qc_summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
