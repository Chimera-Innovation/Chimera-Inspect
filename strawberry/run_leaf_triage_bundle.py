#!/usr/bin/env python3
"""Run the leaf-focused batch bundle and build the review UI."""

from __future__ import annotations

import argparse
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from batch_utils import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--settings-yaml", type=Path, default=REPO_ROOT / "config" / "settings.yaml")
    parser.add_argument("--dataset-yaml", type=Path, default=None)
    parser.add_argument("--class-map", type=Path, default=None)
    parser.add_argument("--leaf-class-id", type=int, default=None)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument("--open-ui", action=argparse.BooleanOptionalAction, default=True)
    return parser


def run_step(command: List[str], cwd: Path) -> None:
    result = subprocess.run(command, cwd=str(cwd), check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main() -> None:
    args = build_parser().parse_args()
    strawberry_dir = Path(__file__).parent
    review_dir = args.output_root / "leaf_review_queue"
    ui_dir = args.output_root / "leaf_ui"

    pipeline_cmd = [
        sys.executable,
        str(strawberry_dir / "run_full_batch_pipeline.py"),
        "--manifest-csv",
        str(args.manifest_csv),
        "--output-root",
        str(args.output_root),
        "--stages",
        "leaf",
        "dino",
        "vllm",
        "qc",
        "--mask-dir",
        str(args.mask_dir),
        "--settings-yaml",
        str(args.settings_yaml),
    ]
    if args.dataset_yaml:
        pipeline_cmd.extend(["--dataset-yaml", str(args.dataset_yaml)])
    if args.class_map:
        pipeline_cmd.extend(["--class-map", str(args.class_map)])
    if args.leaf_class_id is not None:
        pipeline_cmd.extend(["--leaf-class-id", str(args.leaf_class_id)])
    if args.batch_id:
        pipeline_cmd.extend(["--batch-id", args.batch_id])
    if args.image_id_filter:
        pipeline_cmd.extend(["--image-id-filter", args.image_id_filter])
    if args.limit is not None:
        pipeline_cmd.extend(["--limit", str(args.limit)])
    if args.retry_failed:
        pipeline_cmd.append("--retry-failed")
    if args.skip_complete:
        pipeline_cmd.append("--skip-complete")

    review_cmd = [
        sys.executable,
        str(strawberry_dir / "export_review_queue.py"),
        "--manifest-csv",
        str(args.manifest_csv),
        "--output-root",
        str(args.output_root),
        "--output-dir",
        str(review_dir),
    ]
    if args.batch_id:
        review_cmd.extend(["--batch-id", args.batch_id])
    if args.image_id_filter:
        review_cmd.extend(["--image-id-filter", args.image_id_filter])
    if args.limit is not None:
        review_cmd.extend(["--limit", str(args.limit)])

    ui_cmd = [
        sys.executable,
        str(strawberry_dir / "build_leaf_review_ui.py"),
        "--manifest-csv",
        str(args.manifest_csv),
        "--output-root",
        str(args.output_root),
        "--output-dir",
        str(ui_dir),
        "--review-queue-jsonl",
        str(review_dir / "review_queue.jsonl"),
    ]
    if args.batch_id:
        ui_cmd.extend(["--batch-id", args.batch_id])
    if args.image_id_filter:
        ui_cmd.extend(["--image-id-filter", args.image_id_filter])
    if args.limit is not None:
        ui_cmd.extend(["--limit", str(args.limit)])

    run_step(pipeline_cmd, strawberry_dir)
    run_step(review_cmd, strawberry_dir)
    run_step(ui_cmd, strawberry_dir)

    index_html = ui_dir / "index.html"
    write_json(
        args.output_root / "leaf_bundle_summary.json",
        {
            "pipeline_cmd": pipeline_cmd,
            "review_cmd": review_cmd,
            "ui_cmd": ui_cmd,
            "index_html": str(index_html),
        },
    )
    if args.open_ui and index_html.exists():
        webbrowser.open(index_html.resolve().as_uri())
    print({"index_html": str(index_html)})


if __name__ == "__main__":
    main()
