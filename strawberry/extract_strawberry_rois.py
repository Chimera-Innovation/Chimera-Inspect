#!/usr/bin/env python3
"""
Extract strawberry ROI crops from semantic masks.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import cv2

from strawberry_seg_dataset import load_class_map

TARGET_CLASSES = ["leaf", "ripe_fruit", "unripe_fruit", "small_green", "large_green", "detached_fruit"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--class-map", type=Path, default=None)
    parser.add_argument("--padding", type=int, default=24)
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    crops_root = args.output_dir / "crop_images"
    masks_root = args.output_dir / "crop_masks"
    crops_root.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)

    class_map = load_class_map(args.class_map)
    target_ids = {name: class_map[name] for name in TARGET_CLASSES if name in class_map}

    rows: List[Dict[str, object]] = []
    mask_paths = sorted(args.mask_dir.glob("*.png"))
    if args.limit is not None:
        mask_paths = mask_paths[: args.limit]

    for mask_path in mask_paths:
        image_path = args.image_dir / f"{mask_path.stem}.jpg"
        if not image_path.exists():
            image_path = args.image_dir / f"{mask_path.stem}.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None:
            continue
        height, width = mask.shape[:2]

        for class_name, class_id in target_ids.items():
            binary = (mask == class_id).astype("uint8")
            num_components, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for component_id in range(1, num_components):
                area = int(stats[component_id, cv2.CC_STAT_AREA])
                if area < args.min_area:
                    continue
                x = int(stats[component_id, cv2.CC_STAT_LEFT])
                y = int(stats[component_id, cv2.CC_STAT_TOP])
                w = int(stats[component_id, cv2.CC_STAT_WIDTH])
                h = int(stats[component_id, cv2.CC_STAT_HEIGHT])
                left = max(0, x - args.padding)
                top = max(0, y - args.padding)
                right = min(width, x + w + args.padding)
                bottom = min(height, y + h + args.padding)

                crop_image = image[top:bottom, left:right]
                crop_mask = mask[top:bottom, left:right]
                class_crop_dir = crops_root / class_name
                class_mask_dir = masks_root / class_name
                class_crop_dir.mkdir(parents=True, exist_ok=True)
                class_mask_dir.mkdir(parents=True, exist_ok=True)

                base_name = f"{mask_path.stem}_{class_name}_{component_id:03d}"
                crop_path = class_crop_dir / f"{base_name}.png"
                mask_crop_path = class_mask_dir / f"{base_name}.png"
                cv2.imwrite(str(crop_path), crop_image)
                cv2.imwrite(str(mask_crop_path), crop_mask)

                rows.append({
                    "image_name": image_path.name,
                    "mask_name": mask_path.name,
                    "class_name": class_name,
                    "class_id": class_id,
                    "component_id": component_id,
                    "area": area,
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_w": w,
                    "bbox_h": h,
                    "padded_left": left,
                    "padded_top": top,
                    "padded_right": right,
                    "padded_bottom": bottom,
                    "crop_path": str(crop_path),
                    "mask_crop_path": str(mask_crop_path),
                })

    manifest_csv = args.output_dir / "roi_manifest.csv"
    manifest_json = args.output_dir / "roi_manifest.json"
    if rows:
        with manifest_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        manifest_csv.write_text("", encoding="utf-8")
    manifest_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"roi_count={len(rows)}")
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_json={manifest_json}")


if __name__ == "__main__":
    main()
