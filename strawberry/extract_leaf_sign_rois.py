#!/usr/bin/env python3
"""
Extract leaf-sign ROI crops and morphology-aware metadata from semantic masks.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from leaf_morphology import contour_features
from strawberry_seg_dataset import load_class_map, normalize_class_name, padded_square_box


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--class-map", type=Path, default=None)
    parser.add_argument("--leaf-class-id", type=int, default=None)
    parser.add_argument("--context-padding", type=float, default=0.35)
    parser.add_argument("--tight-padding", type=float, default=0.08)
    parser.add_argument("--min-area", type=int, default=300)
    parser.add_argument("--min-side", type=int, default=24)
    parser.add_argument("--merge-gap-px", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--morphology-json", type=Path, default=None)
    parser.add_argument("--morphology-csv", type=Path, default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser


def load_external_morphology(path: Optional[Path]) -> Dict[Tuple[str, int], Dict[str, object]]:
    if path is None or not path.exists():
        return {}
    suffix = path.suffix.lower()
    rows: List[Dict[str, object]] = []
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            rows = [dict(row) for row in data]
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
    out: Dict[Tuple[str, int], Dict[str, object]] = {}
    for row in rows:
        image_name = str(row.get("image_name") or "").strip()
        component_index = row.get("component_index")
        if not image_name or component_index in (None, ""):
            continue
        try:
            key = (image_name, int(float(component_index)))
        except ValueError:
            continue
        out[key] = row
    return out


def resolve_leaf_class_id(class_map_path: Optional[Path], explicit_leaf_class_id: Optional[int]) -> int:
    if explicit_leaf_class_id is not None:
        return int(explicit_leaf_class_id)
    class_map = load_class_map(class_map_path)
    leaf_key = normalize_class_name("leaf")
    if leaf_key not in class_map:
        raise ValueError("Leaf class is missing from the class map and --leaf-class-id was not provided.")
    return int(class_map[leaf_key])


def maybe_image_path(image_dir: Path, stem: str) -> Optional[Path]:
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = image_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def merged_component_labels(binary_mask: np.ndarray, merge_gap_px: int) -> Tuple[int, np.ndarray, np.ndarray]:
    work_mask = binary_mask.astype(np.uint8)
    if merge_gap_px > 0:
        kernel_size = max(1, merge_gap_px * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        work_mask = cv2.dilate(work_mask, kernel, iterations=1)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(work_mask, connectivity=8)
    return component_count, labels, stats


def mask_to_bbox(component_mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(component_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1
    return (left, top, right, bottom)


def crop_box(image: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = box
    return image[top:bottom, left:right]


def component_records(
    binary_mask: np.ndarray,
    min_area: int,
    min_side: int,
    merge_gap_px: int,
) -> Iterable[Tuple[int, np.ndarray, Tuple[int, int, int, int], int]]:
    component_count, labels, _stats = merged_component_labels(binary_mask, merge_gap_px)
    component_index = 0
    for component_id in range(1, component_count):
        component_mask = ((labels == component_id) & (binary_mask > 0)).astype(np.uint8)
        area = int(component_mask.sum())
        if area < min_area:
            continue
        bbox = mask_to_bbox(component_mask)
        if bbox is None:
            continue
        left, top, right, bottom = bbox
        if (right - left) < min_side or (bottom - top) < min_side:
            continue
        yield component_index, component_mask, bbox, area
        component_index += 1


def to_float(value: object) -> Optional[float]:
    if value in (None, ""):
        return None
    return float(value)


def morphology_payload(contour: np.ndarray, external: Optional[Dict[str, object]]) -> Dict[str, object]:
    inline = contour_features(contour)
    payload = {
        "area": float(inline.get("area") or 0.0),
        "perimeter": to_float(inline.get("perimeter")),
        "aspect_ratio": to_float(inline.get("aspect_ratio")),
        "solidity": to_float(inline.get("solidity")),
        "extent": to_float(inline.get("extent")),
        "convex_hull_ratio": to_float(inline.get("convex_hull_area_ratio")),
        "eccentricity": to_float(inline.get("eccentricity")),
        "contour_roughness_proxy": to_float(inline.get("contour_roughness")),
        "circularity": to_float(inline.get("circularity")),
    }
    if external:
        for src_key, dst_key in (
            ("perimeter", "perimeter"),
            ("aspect_ratio", "aspect_ratio"),
            ("solidity", "solidity"),
            ("extent", "extent"),
            ("convex_hull_area_ratio", "convex_hull_ratio"),
            ("eccentricity", "eccentricity"),
            ("contour_roughness", "contour_roughness_proxy"),
            ("circularity", "circularity"),
        ):
            value = to_float(external.get(src_key))
            if value is not None:
                payload[dst_key] = value
    return payload


def main() -> None:
    args = build_parser().parse_args()
    leaf_class_id = resolve_leaf_class_id(args.class_map, args.leaf_class_id)
    external_morphology = load_external_morphology(args.morphology_json)
    if not external_morphology:
        external_morphology = load_external_morphology(args.morphology_csv)

    output_dir = args.output_dir
    tight_dir = output_dir / "tight_images" / "leaf"
    context_dir = output_dir / "context_images" / "leaf"
    mask_dir = output_dir / "masks" / "leaf"
    context_mask_dir = output_dir / "context_masks" / "leaf"
    overlay_dir = output_dir / "overlays" / "leaf"
    for path in (tight_dir, context_dir, mask_dir, context_mask_dir, overlay_dir):
        path.mkdir(parents=True, exist_ok=True)

    mask_paths = sorted(args.mask_dir.glob("*.png"))
    if args.limit is not None:
        mask_paths = mask_paths[: args.limit]

    print(json.dumps({
        "image_dir": str(args.image_dir),
        "mask_dir": str(args.mask_dir),
        "output_dir": str(output_dir),
        "leaf_class_id": leaf_class_id,
        "images_planned": len(mask_paths),
        "save_overlays": bool(args.save_overlays),
        "skip_existing": bool(args.skip_existing),
        "progress_every": args.progress_every,
    }, indent=2), flush=True)

    rows: List[Dict[str, object]] = []
    images_seen = 0
    skipped_missing_image = 0
    skipped_empty_leaf = 0
    skipped_small = 0
    reused_existing = 0
    external_matches = 0

    for image_index, mask_path in enumerate(mask_paths, start=1):
        image_path = maybe_image_path(args.image_dir, mask_path.stem)
        if image_path is None:
            skipped_missing_image += 1
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None:
            skipped_missing_image += 1
            continue
        images_seen += 1

        binary_mask = (mask == leaf_class_id).astype(np.uint8)
        if int(binary_mask.sum()) == 0:
            skipped_empty_leaf += 1
            continue

        image_h, image_w = image.shape[:2]
        component_found = False
        for component_index, component_mask, bbox, area in component_records(
            binary_mask,
            min_area=args.min_area,
            min_side=args.min_side,
            merge_gap_px=args.merge_gap_px,
        ):
            component_found = True
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                skipped_small += 1
                continue
            contour = max(contours, key=cv2.contourArea)
            tight_box = padded_square_box(bbox, image_w, image_h, args.tight_padding)
            context_box = padded_square_box(bbox, image_w, image_h, args.context_padding)
            roi_id = f"{mask_path.stem}_leaf_{component_index + 1:03d}"

            tight_crop_path = tight_dir / f"{roi_id}.png"
            context_crop_path = context_dir / f"{roi_id}.png"
            tight_mask_path = mask_dir / f"{roi_id}.png"
            context_mask_path = context_mask_dir / f"{roi_id}.png"
            overlay_path = overlay_dir / f"{roi_id}.png"

            if args.skip_existing and tight_crop_path.exists() and context_crop_path.exists() and tight_mask_path.exists() and context_mask_path.exists() and (not args.save_overlays or overlay_path.exists()):
                reused_existing += 1
            else:
                tight_crop = crop_box(image, tight_box)
                context_crop = crop_box(image, context_box)
                tight_mask_crop = crop_box(component_mask * 255, tight_box)
                context_mask_crop = crop_box(component_mask * 255, context_box)
                cv2.imwrite(str(tight_crop_path), tight_crop)
                cv2.imwrite(str(context_crop_path), context_crop)
                cv2.imwrite(str(tight_mask_path), tight_mask_crop)
                cv2.imwrite(str(context_mask_path), context_mask_crop)
                if args.save_overlays:
                    overlay = image.copy()
                    left, top, right, bottom = bbox
                    cv2.rectangle(overlay, (left, top), (right - 1, bottom - 1), (0, 255, 0), 3)
                    cv2.imwrite(str(overlay_path), overlay)

            external_key = (image_path.name, component_index)
            external_row = external_morphology.get(external_key)
            if external_row is not None:
                external_matches += 1
            morph = morphology_payload(contour, external_row)
            row = {
                "roi_id": roi_id,
                "task_type": "leaf_sign",
                "image_id": mask_path.stem,
                "image_name": image_path.name,
                "mask_name": mask_path.name,
                "class_name": "leaf",
                "class_id": leaf_class_id,
                "component_index": component_index,
                "pixel_area": area,
                "bbox_xyxy": json.dumps([bbox[0], bbox[1], bbox[2], bbox[3]], ensure_ascii=True),
                "bbox_left": bbox[0],
                "bbox_top": bbox[1],
                "bbox_right": bbox[2],
                "bbox_bottom": bbox[3],
                "bbox_width": bbox[2] - bbox[0],
                "bbox_height": bbox[3] - bbox[1],
                "tight_left": tight_box[0],
                "tight_top": tight_box[1],
                "tight_right": tight_box[2],
                "tight_bottom": tight_box[3],
                "context_left": context_box[0],
                "context_top": context_box[1],
                "context_right": context_box[2],
                "context_bottom": context_box[3],
                "tight_crop_path": str(tight_crop_path),
                "context_crop_path": str(context_crop_path),
                "tight_mask_path": str(tight_mask_path),
                "context_mask_path": str(context_mask_path),
                "context_path": str(context_crop_path),
                "mask_path": str(tight_mask_path),
                "source_image": str(image_path),
                "source_image_path": str(image_path),
                "source_mask_path": str(mask_path),
                "overlay_path": str(overlay_path) if args.save_overlays else "",
                "morphology_source": "external_match" if external_row is not None else "inline",
                "source_tag": "leaf_segmentation",
                "merge_gap_px": args.merge_gap_px,
                **morph,
                "morphology_features_json": json.dumps(morph, ensure_ascii=True),
                "external_morphology_json": json.dumps(external_row, ensure_ascii=True) if external_row is not None else "",
            }
            rows.append(row)

        if not component_found:
            skipped_small += 1

        if args.progress_every > 0 and (image_index == 1 or image_index == len(mask_paths) or image_index % args.progress_every == 0):
            print(json.dumps({
                "progress_image": image_index,
                "images_total": len(mask_paths),
                "leaf_roi_count": len(rows),
                "images_loaded": images_seen,
                "skipped_missing_image": skipped_missing_image,
                "skipped_empty_leaf": skipped_empty_leaf,
                "skipped_small_or_invalid": skipped_small,
                "reused_existing": reused_existing,
                "external_morphology_matches": external_matches,
            }), flush=True)

    manifest_csv = output_dir / "leaf_roi_manifest.csv"
    manifest_json = output_dir / "leaf_roi_manifest.json"
    summary_json = output_dir / "leaf_roi_summary.json"

    if rows:
        fieldnames = list(rows[0].keys())
        with manifest_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        manifest_csv.write_text("", encoding="utf-8")
    manifest_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    summary = {
        "image_dir": str(args.image_dir),
        "mask_dir": str(args.mask_dir),
        "output_dir": str(output_dir),
        "leaf_class_id": leaf_class_id,
        "images_considered": len(mask_paths),
        "images_loaded": images_seen,
        "leaf_roi_count": len(rows),
        "skipped_missing_image": skipped_missing_image,
        "skipped_empty_leaf": skipped_empty_leaf,
        "skipped_small_or_invalid": skipped_small,
        "reused_existing": reused_existing,
        "external_morphology_matches": external_matches,
        "merge_gap_px": args.merge_gap_px,
        "min_area": args.min_area,
        "min_side": args.min_side,
        "tight_padding": args.tight_padding,
        "context_padding": args.context_padding,
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_json={manifest_json}")
    print(f"summary_json={summary_json}")


if __name__ == "__main__":
    main()
