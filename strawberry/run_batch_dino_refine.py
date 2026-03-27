#!/usr/bin/env python3
"""Batch wrapper for fruit DINO-ready manifests and leaf-sign DINO scaffold outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from artifact_paths import ImageArtifactPaths
from batch_utils import STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, normalize_manifest_row, read_json, read_manifest_rows, run_logged_command, select_manifest_rows, set_stage_status, stage_dependency_ready, summarize_stage_status, write_json, write_manifest_rows


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(0, len(lines) - 1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--fruit-min-mask-area", type=int, default=24)
    parser.add_argument("--leaf-device", default="auto")
    parser.add_argument("--leaf-mode", choices=["embedding_only", "anomaly_stub", "weak_supervision_stub"], default="anomaly_stub")
    parser.add_argument("--leaf-crop-field", default="context_crop_path")
    parser.add_argument("--leaf-dinov2-model", default="vit_small_patch14_dinov2")
    parser.add_argument("--leaf-dinov2-pretrained", action="store_true")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected = select_manifest_rows(rows, stage="dino", batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit, retry_failed=args.retry_failed, skip_complete=args.skip_complete)

    attempted = 0
    progress = tqdm(selected, desc="DINO", unit="img", dynamic_ncols=True)
    for row in progress:
        attempted += 1
        progress.set_postfix_str(row["image_id"][:24])
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        paths.ensure()
        if not stage_dependency_ready(row, "dino"):
            set_stage_status(row, "dino", STATUS_SKIPPED, last_error="sam_or_leaf_not_complete")
            continue

        fruit_ready = False
        leaf_ready = False
        sam_manifest = paths.sam_dir / "run" / "sam_refined_manifest.json"
        if sam_manifest.exists():
            fruit_cmd = ["python3", str(Path(__file__).with_name("export_sam_refined_to_dino_manifest.py")), "--sam-manifest", str(sam_manifest), "--output-dir", str(paths.dino_dir / "fruit_manifest"), "--min-mask-area", str(args.fruit_min_mask_area), "--source-tag", "batch_sam_refined"]
            fruit_result = run_logged_command(fruit_cmd, paths.dino_dir / "fruit_manifest" / "fruit_manifest.log", cwd=Path(__file__).parent)
            if fruit_result.returncode != 0:
                set_stage_status(row, "dino", STATUS_FAILED, last_error=f"fruit_dino_manifest_failed:{fruit_result.returncode}", increment_error=True)
                continue
            fruit_ready = True

        leaf_manifest = paths.leaf_dir / "manifest" / "leaf_sign_manifest.csv"
        if leaf_manifest.exists() and count_csv_rows(leaf_manifest) > 0:
            leaf_cmd = ["python3", str(Path(__file__).with_name("train_dino_leaf_sign.py")), "--manifest", str(leaf_manifest), "--output-dir", str(paths.dino_dir / "leaf_sign"), "--device", args.leaf_device, "--mode", args.leaf_mode, "--crop-field", args.leaf_crop_field, "--dinov2-model", args.leaf_dinov2_model]
            if args.leaf_dinov2_pretrained:
                leaf_cmd.append("--dinov2-pretrained")
            leaf_result = run_logged_command(leaf_cmd, paths.dino_dir / "leaf_sign" / "leaf_sign.log", cwd=Path(__file__).parent)
            if leaf_result.returncode != 0:
                set_stage_status(row, "dino", STATUS_FAILED, last_error=f"leaf_dino_failed:{leaf_result.returncode}", increment_error=True)
                continue
            leaf_ready = True

        summary = {
            "image_id": row["image_id"],
            "fruit_dino_manifest_csv": str(paths.dino_dir / "fruit_manifest" / "dinov2_roi_manifest.csv") if fruit_ready else "",
            "fruit_roi_count": count_csv_rows(paths.dino_dir / "fruit_manifest" / "dinov2_roi_manifest.csv") if fruit_ready else 0,
            "leaf_embeddings_path": str(paths.dino_dir / "leaf_sign" / "leaf_sign_embeddings.pt") if leaf_ready else "",
            "leaf_anomaly_json": str(paths.dino_dir / "leaf_sign" / "leaf_sign_anomaly_scores.json") if leaf_ready else "",
            "leaf_summary": read_json(paths.dino_dir / "leaf_sign" / "leaf_sign_summary.json", default={}) if leaf_ready else {},
            "notes": "fruit_manifest_only" if fruit_ready and not leaf_ready else ("leaf_only" if leaf_ready and not fruit_ready else "no_dino_inputs" if not fruit_ready and not leaf_ready else "fruit_and_leaf"),
        }
        write_json(paths.summary_path("dino"), summary)
        set_stage_status(row, "dino", STATUS_COMPLETE)

    progress.close()
    write_manifest_rows(args.manifest_csv, rows)
    report = {"stage": "dino", "attempted": attempted, "selected": len(selected), "status_counts": summarize_stage_status(rows, "dino")}
    write_json(args.output_root / "reports" / "run_batch_dino_refine_summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
