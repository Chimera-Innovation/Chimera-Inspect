#!/usr/bin/env python3
"""
Train the DINOv2-based strawberry crop refinement head on YOLO/SAM ROI manifests.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--crop-field", default="tight_crop_path")
    parser.add_argument("--dinov2-model", default="vit_small_patch14_dinov2")
    parser.add_argument("--dinov2-pretrained", action="store_true")
    parser.add_argument("--embedding-cache", type=Path, default=None)
    parser.add_argument("--min-area", type=int, default=24)
    parser.add_argument("--max-bbox-coverage", type=float, default=0.35)
    parser.add_argument("--max-context-coverage", type=float, default=0.85)
    return parser


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "roi_manifest": args.roi_manifest,
        "output_dir": args.output_dir,
        "device": args.device,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "image_size": args.image_size,
        "val_fraction": args.val_fraction,
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "seed": args.seed,
        "patience": args.patience,
        "crop_field": args.crop_field,
        "dinov2_model": args.dinov2_model,
        "dinov2_pretrained": args.dinov2_pretrained,
        "embedding_cache": args.embedding_cache,
        "min_area": args.min_area,
        "max_bbox_coverage": args.max_bbox_coverage,
        "max_context_coverage": args.max_context_coverage,
    }
    print(json.dumps(json_safe(config), indent=2))

    command = [
        sys.executable,
        str(Path(__file__).with_name("train_strawberry_roi_classifier.py")),
        "--roi-manifest", str(args.roi_manifest),
        "--output-dir", str(args.output_dir),
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--weight-decay", str(args.weight_decay),
        "--image-size", str(args.image_size),
        "--val-fraction", str(args.val_fraction),
        "--seed", str(args.seed),
        "--patience", str(args.patience),
        "--crop-field", args.crop_field,
        "--feature-mode", "dinov2_stub",
        "--dinov2-model", args.dinov2_model,
        "--min-area", str(args.min_area),
        "--max-bbox-coverage", str(args.max_bbox_coverage),
        "--max-context-coverage", str(args.max_context_coverage),
    ]
    if args.max_train_samples is not None:
        command.extend(["--max-train-samples", str(args.max_train_samples)])
    if args.max_val_samples is not None:
        command.extend(["--max-val-samples", str(args.max_val_samples)])
    if args.dinov2_pretrained:
        command.append("--dinov2-pretrained")
    if args.embedding_cache is not None:
        command.extend(["--embedding-cache", str(args.embedding_cache)])

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
