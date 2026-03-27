#!/usr/bin/env python3
"""
Stub for future DINOv2 ROI training on strawberry plant-part crops.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from strawberry_roi_dataset import StrawberryRoiDataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-manifest", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--crop-field", default="context_crop_path")
    parser.add_argument("--image-size", type=int, default=224)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = StrawberryRoiDataset(
        manifest_path=args.roi_manifest,
        image_size=args.image_size,
        crop_field=args.crop_field,
        augment=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded ROI records: {len(dataset)}")
    print(f"Class counts: {dataset.class_counts()}")
    if len(dataset) > 0:
        _tensor, label, metadata = dataset[0]
        print(f"First sample label index: {label}")
        print(f"First sample metadata: {metadata}")
    print("This file is intentionally a stub.")
    print("Planned next interfaces:")
    print("- ROI crop dataset loading")
    print("- DINOv2 embedding extraction")
    print("- plant-part classification head")
    print("- leaf morphology / anomaly head")
    print("- retrieval memory over ROI embeddings")
    print("TODO: add fruit detail head training")
    print("TODO: add leaf morphology / anomaly head training")
    print("TODO: add ROI retrieval memory export")


if __name__ == "__main__":
    main()
