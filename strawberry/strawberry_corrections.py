#!/usr/bin/env python3
"""
Correction-file contract and helpers for human-in-the-loop strawberry review.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np


def _normalize_points(points: Iterable[Iterable[float]]) -> np.ndarray:
    arr = np.asarray([[float(x), float(y)] for x, y in points], dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2:
        raise ValueError(f"Polygon must have shape [N,2] with N>=3, got {arr.shape}")
    return arr


def polygons_to_mask(polygons: List[List[List[float]]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if not polygons:
        return mask.astype(bool)
    pts = [_normalize_points(poly).round().astype(np.int32) for poly in polygons]
    cv2.fillPoly(mask, pts, color=255)
    return mask > 0


def empty_corrections_payload() -> Dict[str, object]:
    return {"version": 1, "images": []}


def template_for_image(image_id: str) -> Dict[str, object]:
    return {
        "version": 1,
        "images": [
            {
                "image_id": image_id,
                "bed_row_roi": {"mode": "union", "polygons": []},
                "include_regions": [],
                "ignore_regions": [],
                "class_overrides": [],
                "notes": "",
            }
        ],
    }


def load_correction_map(path: Path | None) -> Dict[str, dict]:
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    images = payload.get("images", [])
    by_id: Dict[str, dict] = {}
    for item in images:
        image_id = str(item.get("image_id", "")).strip()
        if image_id:
            by_id[image_id] = item
    return by_id


def apply_roi_corrections(base_roi_mask: np.ndarray, correction: dict | None) -> Tuple[np.ndarray, Dict[str, object]]:
    roi_mask = np.array(base_roi_mask, dtype=bool, copy=True)
    meta = {
        "correction_applied": False,
        "bed_row_roi_mode": "estimated",
        "include_region_count": 0,
        "ignore_region_count": 0,
        "class_override_count": 0,
    }
    if not correction:
        return roi_mask, meta

    height, width = roi_mask.shape[:2]
    bed_roi = correction.get("bed_row_roi") or {}
    polygons = bed_roi.get("polygons") or []
    mode = str(bed_roi.get("mode", "union")).lower()
    if polygons:
        poly_mask = polygons_to_mask(polygons, height, width)
        roi_mask = poly_mask if mode == "replace" else (roi_mask | poly_mask)
        meta["correction_applied"] = True
        meta["bed_row_roi_mode"] = mode

    for region in correction.get("include_regions") or []:
        polygons = region.get("polygons") or []
        if polygons:
            roi_mask |= polygons_to_mask(polygons, height, width)
            meta["include_region_count"] += 1
            meta["correction_applied"] = True

    for region in correction.get("ignore_regions") or []:
        polygons = region.get("polygons") or []
        if polygons:
            roi_mask &= ~polygons_to_mask(polygons, height, width)
            meta["ignore_region_count"] += 1
            meta["correction_applied"] = True

    class_overrides = correction.get("class_overrides") or []
    meta["class_override_count"] = len(class_overrides)
    if class_overrides:
        meta["correction_applied"] = True

    return roi_mask, meta


def validate_payload(payload: Dict[str, object]) -> List[str]:
    errors: List[str] = []
    if int(payload.get("version", 0)) != 1:
        errors.append("Expected version=1")
    images = payload.get("images")
    if not isinstance(images, list):
        errors.append("Expected images to be a list")
        return errors
    for idx, item in enumerate(images):
        if not isinstance(item, dict):
            errors.append(f"images[{idx}] must be an object")
            continue
        if not str(item.get("image_id", "")).strip():
            errors.append(f"images[{idx}] missing image_id")
        for key in ("include_regions", "ignore_regions", "class_overrides"):
            value = item.get(key, [])
            if not isinstance(value, list):
                errors.append(f"images[{idx}].{key} must be a list")
        bed_roi = item.get("bed_row_roi", {})
        if bed_roi and not isinstance(bed_roi, dict):
            errors.append(f"images[{idx}].bed_row_roi must be an object")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrections-json", type=Path, default=None)
    parser.add_argument("--init-template", type=Path, default=None)
    parser.add_argument("--image-id", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.init_template is not None:
        if not args.image_id:
            raise ValueError("--image-id is required with --init-template")
        payload = template_for_image(args.image_id)
        args.init_template.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"template_json={args.init_template}")
        return

    if args.corrections_json is None:
        print(json.dumps(empty_corrections_payload(), indent=2))
        return

    payload = json.loads(args.corrections_json.read_text(encoding="utf-8"))
    errors = validate_payload(payload)
    print(json.dumps({"path": str(args.corrections_json), "valid": not errors, "errors": errors}, indent=2))


if __name__ == "__main__":
    main()
