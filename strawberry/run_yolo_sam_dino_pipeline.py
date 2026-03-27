#!/usr/bin/env python3
"""
Run YOLO prediction, SAM refinement, and DINO manifest export in sequence.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List

import yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained YOLO checkpoint")
    parser.add_argument("--dataset-yaml", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--predict-name", default="predict")
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--sam-model-type", default="vit_t")
    parser.add_argument("--sam-checkpoint-path", default="")
    parser.add_argument("--sam-min-mask-area", type=int, default=24)
    parser.add_argument("--allowed-classes", nargs="*", default=None)
    parser.add_argument("--exist-ok", action="store_true")
    return parser


def load_dataset_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid dataset yaml: {path}")
    return data


def run_command(command: List[str]) -> None:
    print(json.dumps({"running": command}, indent=2))
    subprocess.run(command, check=True)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset_yaml(args.dataset_yaml)
    root = Path(str(dataset.get("path", args.dataset_yaml.parent))).resolve()
    image_dir = (root / str(dataset[args.split])).resolve()

    predict_root = args.output_dir / "predict"
    sam_root = args.output_dir / "sam_refined"
    dino_root = args.output_dir / "dino_manifest"

    predict_cmd = [
        sys.executable,
        str(Path(__file__).with_name("predict_yolo_fruit.py")),
        "--model", args.model,
        "--dataset-yaml", str(args.dataset_yaml),
        "--split", args.split,
        "--imgsz", str(args.imgsz),
        "--conf", str(args.conf),
        "--iou", str(args.iou),
        "--max-det", str(args.max_det),
        "--device", args.device,
        "--project", str(predict_root),
        "--name", args.predict_name,
    ]
    if args.exist_ok:
        predict_cmd.append("--exist-ok")
    if args.save_overlays:
        predict_cmd.append("--save-overlays")
    run_command(predict_cmd)

    predict_run_dir = predict_root / args.predict_name
    labels_dir = predict_run_dir / "labels"

    sam_cmd = [
        sys.executable,
        str(Path(__file__).with_name("refine_yolo_boxes_with_sam.py")),
        "--image-dir", str(image_dir),
        "--labels-dir", str(labels_dir),
        "--output-dir", str(sam_root),
        "--device", args.device,
        "--model-type", args.sam_model_type,
        "--min-mask-area", str(args.sam_min_mask_area),
    ]
    if args.sam_checkpoint_path:
        sam_cmd.extend(["--checkpoint-path", args.sam_checkpoint_path])
    if args.limit_images is not None:
        sam_cmd.extend(["--limit-images", str(args.limit_images)])
    if args.save_overlays:
        sam_cmd.append("--save-overlays")
    run_command(sam_cmd)

    export_cmd = [
        sys.executable,
        str(Path(__file__).with_name("export_sam_refined_to_dino_manifest.py")),
        "--sam-manifest", str(sam_root / "sam_refined_manifest.json"),
        "--output-dir", str(dino_root),
        "--min-mask-area", str(args.sam_min_mask_area),
        "--source-tag", "yolo_predict_sam_refined",
    ]
    if args.allowed_classes:
        export_cmd.extend(["--allowed-classes", *args.allowed_classes])
    run_command(export_cmd)

    summary = {
        "dataset_yaml": str(args.dataset_yaml),
        "split": args.split,
        "image_dir": str(image_dir),
        "predict_run_dir": str(predict_run_dir),
        "predict_labels_dir": str(labels_dir),
        "sam_output_dir": str(sam_root),
        "dino_manifest_dir": str(dino_root),
        "dino_manifest_json": str(dino_root / "dinov2_roi_manifest.json"),
        "dino_manifest_csv": str(dino_root / "dinov2_roi_manifest.csv"),
    }
    summary_path = args.output_dir / "yolo_sam_dino_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"summary_json={summary_path}")


if __name__ == "__main__":
    main()
