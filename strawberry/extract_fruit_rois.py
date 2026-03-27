#!/usr/bin/env python3
"""
Extract fruit and flower ROI crops from semantic masks.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from strawberry_seg_dataset import connected_component_boxes, load_class_map, padded_square_box

TARGET_CLASSES = [
    "ripe_fruit",
    "unripe_fruit",
    "small_green",
    "large_green",
    "detached_fruit",
    "flower",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--class-map", default=None, type=Path)
    parser.add_argument("--context-padding", type=float, default=0.35)
    parser.add_argument("--tight-padding", type=int, default=2)
    parser.add_argument("--min-area", type=int, default=24)
    parser.add_argument("--min-side", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-mask-crops", action="store_true")
    return parser


def resolve_image_path(image_dir: Path, stem: str) -> Optional[Path]:
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = image_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def clip_box(box: Tuple[int, int, int, int], width: int, height: int) -> Tuple[int, int, int, int]:
    left, top, right, bottom = box
    left = max(0, min(width, int(left)))
    top = max(0, min(height, int(top)))
    right = max(left + 1, min(width, int(right)))
    bottom = max(top + 1, min(height, int(bottom)))
    return (left, top, right, bottom)


def expand_box_pixels(box: Tuple[int, int, int, int], width: int, height: int, padding: int) -> Tuple[int, int, int, int]:
    left, top, right, bottom = box
    return clip_box((left - padding, top - padding, right + padding, bottom + padding), width, height)


def crop_array(array: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = box
    return array[top:bottom, left:right]


def component_mask(mask: np.ndarray, class_id: int, box: Tuple[int, int, int, int]) -> np.ndarray:
    cropped = crop_array(mask, box)
    return (cropped == class_id).astype(np.uint8) * 255


def save_rows_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tight_root = args.output_dir / "tight_images"
    context_root = args.output_dir / "context_images"
    tight_mask_root = args.output_dir / "tight_masks"
    context_mask_root = args.output_dir / "context_masks"
    tight_root.mkdir(parents=True, exist_ok=True)
    context_root.mkdir(parents=True, exist_ok=True)
    if args.save_mask_crops:
        tight_mask_root.mkdir(parents=True, exist_ok=True)
        context_mask_root.mkdir(parents=True, exist_ok=True)

    class_map = load_class_map(args.class_map)
    target_ids = {name: class_map[name] for name in TARGET_CLASSES if name in class_map}
    missing = [name for name in TARGET_CLASSES if name not in target_ids]
    if missing:
        available = ", ".join(sorted(class_map.keys()))
        raise ValueError(f"Missing classes in class_map.json: {missing}. Available classes: {available}")

    rows: List[Dict[str, object]] = []
    class_counts: Counter[str] = Counter()
    image_counts: Counter[str] = Counter()
    skipped_missing_image = 0
    skipped_invalid = 0
    skipped_tiny = 0

    mask_paths = sorted(args.mask_dir.glob("*.png"))
    if args.limit is not None:
        mask_paths = mask_paths[: args.limit]

    for mask_path in mask_paths:
        image_path = resolve_image_path(args.image_dir, mask_path.stem)
        if image_path is None:
            skipped_missing_image += 1
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None or mask.ndim != 2:
            skipped_invalid += 1
            continue

        height, width = mask.shape[:2]
        image_id = mask_path.stem

        for class_name, class_id in target_ids.items():
            binary = (mask == class_id).astype(np.uint8)
            for component_index, (raw_box, area) in enumerate(connected_component_boxes(binary, args.min_area), start=1):
                left, top, right, bottom = raw_box
                box_width = right - left
                box_height = bottom - top
                if box_width < args.min_side or box_height < args.min_side:
                    skipped_tiny += 1
                    continue

                tight_box = expand_box_pixels(raw_box, width, height, args.tight_padding)
                context_box = padded_square_box(raw_box, width, height, args.context_padding)
                tight_crop = crop_array(image, tight_box)
                context_crop = crop_array(image, context_box)
                if tight_crop.size == 0 or context_crop.size == 0:
                    skipped_invalid += 1
                    continue

                class_tight_dir = tight_root / class_name
                class_context_dir = context_root / class_name
                class_tight_dir.mkdir(parents=True, exist_ok=True)
                class_context_dir.mkdir(parents=True, exist_ok=True)

                base_name = f"{image_id}_{class_name}_{component_index:03d}"
                tight_path = class_tight_dir / f"{base_name}.png"
                context_path = class_context_dir / f"{base_name}.png"
                cv2.imwrite(str(tight_path), tight_crop)
                cv2.imwrite(str(context_path), context_crop)

                tight_mask_path = None
                context_mask_path = None
                if args.save_mask_crops:
                    class_tight_mask_dir = tight_mask_root / class_name
                    class_context_mask_dir = context_mask_root / class_name
                    class_tight_mask_dir.mkdir(parents=True, exist_ok=True)
                    class_context_mask_dir.mkdir(parents=True, exist_ok=True)
                    tight_mask_path = class_tight_mask_dir / f"{base_name}.png"
                    context_mask_path = class_context_mask_dir / f"{base_name}.png"
                    cv2.imwrite(str(tight_mask_path), component_mask(mask, class_id, tight_box))
                    cv2.imwrite(str(context_mask_path), component_mask(mask, class_id, context_box))

                rows.append({
                    "roi_id": base_name,
                    "image_id": image_id,
                    "image_name": image_path.name,
                    "mask_name": mask_path.name,
                    "class_name": class_name,
                    "class_id": class_id,
                    "component_index": component_index,
                    "area": int(area),
                    "bbox_left": left,
                    "bbox_top": top,
                    "bbox_right": right,
                    "bbox_bottom": bottom,
                    "bbox_width": box_width,
                    "bbox_height": box_height,
                    "tight_left": tight_box[0],
                    "tight_top": tight_box[1],
                    "tight_right": tight_box[2],
                    "tight_bottom": tight_box[3],
                    "context_left": context_box[0],
                    "context_top": context_box[1],
                    "context_right": context_box[2],
                    "context_bottom": context_box[3],
                    "tight_crop_path": str(tight_path),
                    "context_crop_path": str(context_path),
                    "tight_mask_path": str(tight_mask_path) if tight_mask_path else "",
                    "context_mask_path": str(context_mask_path) if context_mask_path else "",
                })
                class_counts[class_name] += 1
                image_counts[image_id] += 1

    manifest_csv = args.output_dir / "fruit_roi_manifest.csv"
    manifest_json = args.output_dir / "fruit_roi_manifest.json"
    summary_json = args.output_dir / "fruit_roi_summary.json"

    save_rows_csv(manifest_csv, rows)
    manifest_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = {
        "roi_count": len(rows),
        "image_count": len(image_counts),
        "class_counts": dict(sorted(class_counts.items())),
        "skipped_missing_image": skipped_missing_image,
        "skipped_invalid": skipped_invalid,
        "skipped_tiny": skipped_tiny,
        "config": {
            "context_padding": args.context_padding,
            "tight_padding": args.tight_padding,
            "min_area": args.min_area,
            "min_side": args.min_side,
            "save_mask_crops": bool(args.save_mask_crops),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_json={manifest_json}")


if __name__ == "__main__":
    main()
