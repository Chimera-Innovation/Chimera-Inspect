#!/usr/bin/env python3
"""
Extract leaf morphology features from semantic masks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


def safe_float(value: float | None) -> float | None:
    return None if value is None else float(value)


def contour_features(contour: np.ndarray) -> Dict[str, float | None]:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    bbox_area = float(max(w * h, 1))
    hull = cv2.convexHull(contour)
    hull_area = float(max(cv2.contourArea(hull), 1e-6))
    solidity = area / hull_area
    extent = area / bbox_area
    circularity = (4.0 * math.pi * area) / max(perimeter * perimeter, 1e-6)
    roughness = (perimeter * perimeter) / max(4.0 * math.pi * area, 1e-6)

    eccentricity = None
    if len(contour) >= 5:
        (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        major = max(float(axis_a), float(axis_b))
        minor = min(float(axis_a), float(axis_b))
        if major > 0:
            eccentricity = math.sqrt(max(0.0, 1.0 - (minor * minor) / (major * major)))

    return {
        "area": area,
        "perimeter": perimeter,
        "bbox_width": float(w),
        "bbox_height": float(h),
        "aspect_ratio": float(w) / max(float(h), 1.0),
        "solidity": solidity,
        "extent": extent,
        "convex_hull_area_ratio": area / hull_area,
        "eccentricity": safe_float(eccentricity),
        "contour_roughness": roughness,
        "circularity": circularity,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--leaf-class-id", type=int, default=10)
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

        binary = (mask == args.leaf_class_id).astype(np.uint8)
        num_components, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        component_index = 0
        for component_id in range(1, num_components):
            area = int(stats[component_id, cv2.CC_STAT_AREA])
            if area < args.min_area:
                continue
            component_mask = (labels == component_id).astype(np.uint8)
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            x = int(stats[component_id, cv2.CC_STAT_LEFT])
            y = int(stats[component_id, cv2.CC_STAT_TOP])
            w = int(stats[component_id, cv2.CC_STAT_WIDTH])
            h = int(stats[component_id, cv2.CC_STAT_HEIGHT])
            rows.append({
                "image_name": image_path.name,
                "mask_name": mask_path.name,
                "component_index": component_index,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                **contour_features(contour),
            })
            component_index += 1

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        args.output_csv.write_text("", encoding="utf-8")
    args.output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"leaf_components={len(rows)}")
    print(f"output_csv={args.output_csv}")
    print(f"output_json={args.output_json}")


if __name__ == "__main__":
    main()
