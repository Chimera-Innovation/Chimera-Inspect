#!/usr/bin/env python3
"""Batch wrapper for per-image leaf ROI export and feature extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from artifact_paths import ImageArtifactPaths
from batch_utils import STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, find_file_by_stem, link_or_copy, normalize_manifest_row, read_json, read_manifest_rows, run_logged_command, select_manifest_rows, set_stage_status, stage_dependency_ready, summarize_stage_status, write_json, write_manifest_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--class-map", type=Path, default=None)
    parser.add_argument("--leaf-class-id", type=int, default=None)
    parser.add_argument("--min-area", type=int, default=512)
    parser.add_argument("--min-side", type=int, default=24)
    parser.add_argument("--merge-gap", type=int, default=12)
    parser.add_argument("--context-padding", type=int, default=24)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    return parser


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(0, len(lines) - 1)


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected = select_manifest_rows(rows, stage="leaf", batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit, retry_failed=args.retry_failed, skip_complete=args.skip_complete)

    attempted = 0
    progress = tqdm(selected, desc="Leaf", unit="img", dynamic_ncols=True)
    for row in progress:
        attempted += 1
        progress.set_postfix_str(row["image_id"][:24])
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        paths.ensure()
        if not stage_dependency_ready(row, "leaf"):
            set_stage_status(row, "leaf", STATUS_SKIPPED, last_error="dependency_not_ready")
            continue

        mask_path = find_file_by_stem(args.mask_dir, Path(row["image_name"]).stem)
        if mask_path is None:
            set_stage_status(row, "leaf", STATUS_FAILED, last_error="mask_not_found", increment_error=True)
            continue

        input_image_dir = paths.leaf_dir / "inputs" / "images"
        input_mask_dir = paths.leaf_dir / "inputs" / "masks"
        link_or_copy(Path(row["image_path"]), input_image_dir / row["image_name"])
        link_or_copy(mask_path, input_mask_dir / mask_path.name)

        export_dir = paths.leaf_dir / "export"
        export_cmd = [
            "python3", str(Path(__file__).with_name("extract_leaf_sign_rois.py")),
            "--image-dir", str(input_image_dir),
            "--mask-dir", str(input_mask_dir),
            "--output-dir", str(export_dir),
            "--min-area", str(args.min_area),
            "--min-side", str(args.min_side),
            "--merge-gap", str(args.merge_gap),
            "--context-padding", str(args.context_padding),
        ]
        if args.class_map:
            export_cmd.extend(["--class-map", str(args.class_map)])
        if args.leaf_class_id is not None:
            export_cmd.extend(["--leaf-class-id", str(args.leaf_class_id)])
        if args.save_overlays:
            export_cmd.append("--save-overlays")

        result = run_logged_command(export_cmd, paths.log_path("leaf"), cwd=Path(__file__).parent)
        if result.returncode != 0:
            set_stage_status(row, "leaf", STATUS_FAILED, last_error=f"leaf_export_failed:{result.returncode}", increment_error=True)
            continue

        roi_manifest = export_dir / "leaf_roi_manifest.csv"
        roi_count = count_csv_rows(roi_manifest)
        feature_csv = paths.leaf_dir / "features" / "leaf_sign_features.csv"
        patch_csv = paths.leaf_dir / "patches" / "leaf_patch_candidates.csv"
        leaf_manifest = paths.leaf_dir / "manifest" / "leaf_sign_manifest.csv"

        if roi_count > 0:
            feature_cmd = ["python3", str(Path(__file__).with_name("compute_leaf_sign_features.py")), "--leaf-roi-manifest", str(roi_manifest), "--output-dir", str(paths.leaf_dir / "features")]
            feature_result = run_logged_command(feature_cmd, paths.leaf_dir / "features" / "features.log", cwd=Path(__file__).parent)
            if feature_result.returncode != 0:
                set_stage_status(row, "leaf", STATUS_FAILED, last_error=f"leaf_features_failed:{feature_result.returncode}", increment_error=True)
                continue

            patch_cmd = ["python3", str(Path(__file__).with_name("extract_leaf_patch_candidates.py")), "--leaf-roi-manifest", str(roi_manifest), "--leaf-features-csv", str(feature_csv), "--output-dir", str(paths.leaf_dir / "patches")]
            patch_result = run_logged_command(patch_cmd, paths.leaf_dir / "patches" / "patches.log", cwd=Path(__file__).parent)
            if patch_result.returncode != 0:
                set_stage_status(row, "leaf", STATUS_FAILED, last_error=f"leaf_patches_failed:{patch_result.returncode}", increment_error=True)
                continue

            manifest_cmd = ["python3", str(Path(__file__).with_name("build_leaf_sign_manifest.py")), "--leaf-roi-manifest", str(roi_manifest), "--leaf-features", str(feature_csv), "--patch-manifest", str(patch_csv), "--output-dir", str(paths.leaf_dir / "manifest")]
            manifest_result = run_logged_command(manifest_cmd, paths.leaf_dir / "manifest" / "manifest.log", cwd=Path(__file__).parent)
            if manifest_result.returncode != 0:
                set_stage_status(row, "leaf", STATUS_FAILED, last_error=f"leaf_manifest_failed:{manifest_result.returncode}", increment_error=True)
                continue

        summary = {"image_id": row["image_id"], "mask_path": str(mask_path), "leaf_roi_manifest": str(roi_manifest) if roi_manifest.exists() else "", "leaf_roi_count": roi_count, "feature_csv": str(feature_csv) if feature_csv.exists() else "", "patch_csv": str(patch_csv) if patch_csv.exists() else "", "leaf_manifest_csv": str(leaf_manifest) if leaf_manifest.exists() else "", "leaf_roi_summary": read_json(export_dir / "leaf_roi_summary.json", default={})}
        write_json(paths.summary_path("leaf"), summary)
        set_stage_status(row, "leaf", STATUS_COMPLETE)

    progress.close()
    write_manifest_rows(args.manifest_csv, rows)
    report = {"stage": "leaf", "attempted": attempted, "selected": len(selected), "status_counts": summarize_stage_status(rows, "leaf")}
    write_json(args.output_root / "reports" / "run_batch_leaf_sign_summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
