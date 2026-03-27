#!/usr/bin/env python3
"""Generate per-image QC panels for the Chimera strawberry pipeline."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np
import yaml

VALID_SUFFIXES = {".csv", ".json", ".jsonl"}
WEAK_FRUIT_CLASSES = {"small_green", "large_green", "unripe_fruit"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-image-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--yolo-labels-dir", type=Path, default=None)
    parser.add_argument("--yolo-dataset-yaml", type=Path, default=None)
    parser.add_argument("--sam-manifest", type=Path, default=None)
    parser.add_argument("--leaf-roi-manifest", type=Path, default=None)
    parser.add_argument("--leaf-features", type=Path, default=None)
    parser.add_argument("--leaf-patch-manifest", type=Path, default=None)
    parser.add_argument("--fruit-dino-predictions", type=Path, default=None)
    parser.add_argument("--leaf-anomaly", type=Path, default=None)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--font-scale", type=float, default=0.52)
    parser.add_argument("--include-leaf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-fruit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-patches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-anomaly", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--image-id-filter", default=None)
    return parser


def normalize_path_text(path_text: object) -> str:
    text = str(path_text or "").strip()
    if not text:
        return ""
    return text.replace("/mnt/d/Chimera_Inspect/", "/mnt/d/Chimera-Inspect/")


def existing_path(path_text: object) -> Optional[Path]:
    text = normalize_path_text(path_text)
    if not text:
        return None
    path = Path(text)
    return path if path.exists() else None


def load_rows(path: Optional[Path]) -> List[Dict[str, object]]:
    if path is None:
        return []
    suffix = path.suffix.lower()
    if suffix not in VALID_SUFFIXES:
        raise ValueError(f"Unsupported file suffix: {path}")
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "top_anomalous_leaf_rois" in data:
                rows = list(data.get("top_anomalous_leaf_rois") or [])
                query = data.get("query_result")
                if query:
                    rows.append(query)
                return rows
            if "records" in data and isinstance(data["records"], list):
                return [dict(row) for row in data["records"]]
            raise ValueError(f"Unsupported json structure in {path}")
        return [dict(row) for row in data]
    if suffix == ".jsonl":
        rows: List[Dict[str, object]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_class_names(dataset_yaml: Optional[Path]) -> Dict[int, str]:
    if dataset_yaml is None or not dataset_yaml.exists():
        return {}
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
    names = data.get("names", {})
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {int(key): str(value) for key, value in dict(names).items()}


def parse_yolo_labels(labels_dir: Optional[Path], class_names: Dict[int, str], image_shapes: Dict[str, tuple[int, int]]) -> Dict[str, List[Dict[str, object]]]:
    rows: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    if labels_dir is None or not labels_dir.exists():
        return rows
    for label_path in sorted(labels_dir.glob("*.txt")):
        image_id = label_path.stem
        shape = image_shapes.get(image_id)
        if shape is None:
            continue
        height, width = shape
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            class_id = int(float(parts[0]))
            cx, cy, box_w, box_h = map(float, parts[1:5])
            conf = float(parts[5]) if len(parts) >= 6 else None
            left = int(round((cx - box_w / 2.0) * width))
            top = int(round((cy - box_h / 2.0) * height))
            right = int(round((cx + box_w / 2.0) * width))
            bottom = int(round((cy + box_h / 2.0) * height))
            rows[image_id].append({
                "class_id": class_id,
                "class_name": class_names.get(class_id, str(class_id)),
                "confidence": conf,
                "bbox": [max(0, left), max(0, top), min(width, right), min(height, bottom)],
            })
    return rows


def rows_by_image(rows: Sequence[Dict[str, object]], keys: Sequence[str]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        image_id = ""
        for key in keys:
            value = str(row.get(key) or "").strip()
            if value:
                image_id = Path(value).stem if key.endswith("_path") else value
                break
        if image_id:
            grouped[image_id].append(dict(row))
    return grouped


def feature_map(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    return {str(row.get("roi_id") or ""): dict(row) for row in rows if row.get("roi_id")}


def anomaly_map(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    return {str(row.get("roi_id") or ""): dict(row) for row in rows if row.get("roi_id")}


def fruit_dino_map(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for row in rows:
        roi_id = str(row.get("roi_id") or row.get("instance_id") or "")
        if roi_id:
            out[roi_id] = dict(row)
    return out


def patch_map(rows: Sequence[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("parent_roi_id") or "")].append(dict(row))
    return grouped


def rgba_mask_to_bgr(mask_path: object, expected_shape: tuple[int, int]) -> Optional[np.ndarray]:
    path = existing_path(mask_path)
    if path is None:
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != expected_shape:
        mask = cv2.resize(mask, (expected_shape[1], expected_shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def tint_mask(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    output = base.copy()
    idx = mask > 0
    if not bool(idx.any()):
        return output
    color_arr = np.array(color, dtype=np.float32)
    output[idx] = np.clip((1.0 - alpha) * output[idx].astype(np.float32) + alpha * color_arr, 0, 255).astype(np.uint8)
    return output


def draw_box(image: np.ndarray, bbox: Sequence[int], color: tuple[int, int, int], label: str, font_scale: float) -> None:
    left, top, right, bottom = [int(v) for v in bbox]
    cv2.rectangle(image, (left, top), (max(left + 1, right - 1), max(top + 1, bottom - 1)), color, 2)
    if label:
        cv2.putText(image, label, (left, max(16, top + 16)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)


def fit_panel(image: np.ndarray, width: int, height: int, title: str, font_scale: float) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min((width - 8) / max(w, 1), (height - 34) / max(h, 1))
    resized = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
    top = 28 + (height - 28 - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    cv2.rectangle(canvas, (0, 0), (width - 1, 27), (245, 245, 245), -1)
    cv2.putText(canvas, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def thumbnail_strip(paths: Sequence[object], width: int, height: int, title: str, font_scale: float) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (width - 1, 27), (245, 245, 245), -1)
    cv2.putText(canvas, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 1, cv2.LINE_AA)
    if not paths:
        return canvas
    thumb_h = height - 34
    thumb_w = max(80, (width - 10 - 8 * (len(paths) - 1)) // max(len(paths), 1))
    x = 5
    for item in paths[:6]:
        path = existing_path(item)
        if path is None:
            x += thumb_w + 8
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            x += thumb_w + 8
            continue
        scale = min(thumb_w / max(image.shape[1], 1), thumb_h / max(image.shape[0], 1))
        resized = cv2.resize(image, (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))))
        y = 30 + (thumb_h - resized.shape[0]) // 2
        canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        cv2.rectangle(canvas, (x, 30), (x + thumb_w - 1, 30 + thumb_h - 1), (220, 220, 220), 1)
        x += thumb_w + 8
    return canvas


def join_lines(lines: Iterable[str]) -> List[str]:
    return [line for line in lines if line]


def text_block(lines: Sequence[str], width: int, height: int, font_scale: float) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    y = 24
    for line in lines:
        cv2.putText(canvas, line[:140], (10, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 1, cv2.LINE_AA)
        y += max(18, int(22 * font_scale / 0.52))
        if y > height - 8:
            break
    return canvas


def safe_float(value: object) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def format_float(value: object, digits: int = 3) -> str:
    number = safe_float(value)
    return "" if number is None else f"{number:.{digits}f}"


def parse_filters(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def want_image(image_id: str, filters: Sequence[str]) -> bool:
    if not filters:
        return True
    return any(token in image_id for token in filters)


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlays:
        (args.output_dir / "fruit_overlays").mkdir(parents=True, exist_ok=True)
        (args.output_dir / "leaf_overlays").mkdir(parents=True, exist_ok=True)

    image_paths = sorted([p for p in args.source_image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    filters = parse_filters(args.image_id_filter)
    image_paths = [path for path in image_paths if want_image(path.stem, filters)]
    if args.limit_images is not None:
        image_paths = image_paths[: args.limit_images]
    image_shapes = {path.stem: cv2.imread(str(path), cv2.IMREAD_COLOR).shape[:2] for path in image_paths}

    class_names = load_class_names(args.yolo_dataset_yaml)
    yolo_map = parse_yolo_labels(args.yolo_labels_dir, class_names, image_shapes)
    sam_map = rows_by_image(load_rows(args.sam_manifest), ["image_id", "image_name", "image_path", "source_image_path"])
    leaf_rows = load_rows(args.leaf_roi_manifest)
    leaf_map = rows_by_image(leaf_rows, ["image_id", "image_name", "source_image_path"])
    leaf_roi_by_id = {str(row.get("roi_id") or ""): dict(row) for row in leaf_rows if row.get("roi_id")}
    features_by_roi = feature_map(load_rows(args.leaf_features))
    patches_by_roi = patch_map(load_rows(args.leaf_patch_manifest))
    fruit_dino_by_roi = fruit_dino_map(load_rows(args.fruit_dino_predictions))
    anomaly_by_roi = anomaly_map(load_rows(args.leaf_anomaly))

    summary_rows: List[Dict[str, object]] = []
    for image_path in image_paths:
        image_id = image_path.stem
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        height, width = image.shape[:2]
        fruit_overlay = image.copy()
        leaf_overlay = image.copy()
        yolo_rows = yolo_map.get(image_id, []) if args.include_fruit else []
        sam_rows = sam_map.get(image_id, []) if args.include_fruit else []
        leaf_image_rows = leaf_map.get(image_id, []) if args.include_leaf else []

        fruit_classes = Counter()
        qc_flags: List[str] = []
        top_leaf_anomaly = None
        representative_leaf_feature: Dict[str, object] = {}

        for row in yolo_rows:
            label = row["class_name"]
            conf = row.get("confidence")
            label_text = label if conf is None else f"{label} {conf:.2f}"
            draw_box(fruit_overlay, row["bbox"], (0, 165, 255), label_text, args.font_scale)
            fruit_classes[label] += 1
            area_ratio = ((row["bbox"][2] - row["bbox"][0]) * (row["bbox"][3] - row["bbox"][1])) / max(width * height, 1)
            if area_ratio > 0.8:
                qc_flags.append("oversized_yolo_box")

        for row in sam_rows:
            mask = rgba_mask_to_bgr(row.get("mask_path"), (height, width))
            if mask is not None:
                fruit_overlay = tint_mask(fruit_overlay, mask, (255, 180, 0), 0.24)
            bbox = [int(float(row.get(key) or 0)) for key in ("refined_left", "refined_top", "refined_right", "refined_bottom")]
            label = str(row.get("class_name") or "fruit")
            conf = safe_float(row.get("sam_score"))
            label_text = label if conf is None else f"{label} {conf:.2f}"
            draw_box(fruit_overlay, bbox, (255, 140, 0), label_text, args.font_scale)
            fruit_classes[label] += 1
            area_ratio = max(0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / max(width * height, 1)
            if area_ratio > 0.9:
                qc_flags.append("near_full_frame_sam_crop")
            if area_ratio < 0.002:
                qc_flags.append("tiny_roi")

        leaf_roi_count = 0
        for row in leaf_image_rows:
            leaf_roi_count += 1
            bbox = [int(float(row.get(key) or 0)) for key in ("bbox_left", "bbox_top", "bbox_right", "bbox_bottom")]
            tight_box = [int(float(row.get(key) or 0)) for key in ("tight_left", "tight_top", "tight_right", "tight_bottom")]
            mask = rgba_mask_to_bgr(row.get("tight_mask_path") or row.get("mask_path"), (tight_box[3] - tight_box[1], tight_box[2] - tight_box[0]))
            if mask is not None and tight_box[2] > tight_box[0] and tight_box[3] > tight_box[1]:
                mask_canvas = np.zeros((height, width), dtype=np.uint8)
                y0, y1 = tight_box[1], min(height, tight_box[3])
                x0, x1 = tight_box[0], min(width, tight_box[2])
                mh, mw = y1 - y0, x1 - x0
                if mh > 0 and mw > 0:
                    mask_canvas[y0:y1, x0:x1] = cv2.resize(mask, (mw, mh), interpolation=cv2.INTER_NEAREST)
                    leaf_overlay = tint_mask(leaf_overlay, mask_canvas, (0, 200, 0), 0.22)
                    if float(mask_canvas.sum()) / max((tight_box[2] - tight_box[0]) * (tight_box[3] - tight_box[1]), 1) < 0.02:
                        qc_flags.append("suspiciously_empty_leaf_mask")
            draw_box(leaf_overlay, bbox, (0, 180, 0), str(row.get("class_name") or "leaf"), args.font_scale)
            area_ratio = max(0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / max(width * height, 1)
            if area_ratio < 0.001:
                qc_flags.append("tiny_roi")
            roi_id = str(row.get("roi_id") or "")
            if args.include_patches:
                for patch in patches_by_roi.get(roi_id, []):
                    if tight_box[2] <= tight_box[0] or tight_box[3] <= tight_box[1]:
                        continue
                    left = tight_box[0] + int(float(patch.get("patch_left") or 0))
                    top = tight_box[1] + int(float(patch.get("patch_top") or 0))
                    right = tight_box[0] + int(float(patch.get("patch_right") or 0))
                    bottom = tight_box[1] + int(float(patch.get("patch_bottom") or 0))
                    draw_box(leaf_overlay, [left, top, right, bottom], (0, 0, 255), str(patch.get("patch_type_proxy") or "patch"), args.font_scale * 0.9)
            feature_row = features_by_roi.get(roi_id, {})
            anomaly_row = anomaly_by_roi.get(roi_id, {})
            anomaly_score = safe_float(anomaly_row.get("anomaly_score"))
            if anomaly_score is not None and (top_leaf_anomaly is None or anomaly_score > top_leaf_anomaly):
                top_leaf_anomaly = anomaly_score
                representative_leaf_feature = dict(feature_row)
            elif not representative_leaf_feature and feature_row:
                representative_leaf_feature = dict(feature_row)
            if row and not feature_row and args.include_features:
                qc_flags.append("missing_feature_row")

        if not yolo_rows and not sam_rows and not leaf_image_rows:
            qc_flags.append("no_detections")
        if args.include_fruit and (yolo_rows or sam_rows):
            detected = set(fruit_classes)
            if detected and not (detected & WEAK_FRUIT_CLASSES):
                qc_flags.append("missing_weak_class_crops")
        if top_leaf_anomaly is not None and top_leaf_anomaly > 1.5:
            qc_flags.append("extreme_anomaly_score")

        fruit_count = len(sam_rows) if sam_rows else len(yolo_rows)
        summary_lines = join_lines([
            f"image_id: {image_id}",
            f"fruit_roi_count: {fruit_count}",
            f"leaf_roi_count: {leaf_roi_count}",
            f"fruit_classes: {', '.join(f'{name}({count})' for name, count in sorted(fruit_classes.items())) or 'none'}",
            f"top_leaf_anomaly: {top_leaf_anomaly:.3f}" if top_leaf_anomaly is not None and args.include_anomaly else "top_leaf_anomaly: ",
            f"leaf area: {format_float(representative_leaf_feature.get('morph_area') or representative_leaf_feature.get('area'), 1)}" if args.include_features else "",
            f"leaf aspect_ratio: {format_float(representative_leaf_feature.get('aspect_ratio'))}" if args.include_features else "",
            f"leaf solidity: {format_float(representative_leaf_feature.get('solidity'))}" if args.include_features else "",
            f"leaf roughness: {format_float(representative_leaf_feature.get('contour_roughness') or representative_leaf_feature.get('contour_roughness_proxy'))}" if args.include_features else "",
            f"RGB mean: {format_float(representative_leaf_feature.get('rgb_r_mean'),1)}/{format_float(representative_leaf_feature.get('rgb_g_mean'),1)}/{format_float(representative_leaf_feature.get('rgb_b_mean'),1)}" if args.include_features and representative_leaf_feature else "",
            f"HSV mean: {format_float(representative_leaf_feature.get('hsv_h_mean'),1)}/{format_float(representative_leaf_feature.get('hsv_s_mean'),1)}/{format_float(representative_leaf_feature.get('hsv_v_mean'),1)}" if args.include_features and representative_leaf_feature else "",
            f"Lab mean: {format_float(representative_leaf_feature.get('lab_l_mean'),1)}/{format_float(representative_leaf_feature.get('lab_a_mean'),1)}/{format_float(representative_leaf_feature.get('lab_b_mean'),1)}" if args.include_features and representative_leaf_feature else "",
            f"patchiness: {format_float(representative_leaf_feature.get('patchiness_score'))}" if args.include_features else "",
            f"spot_density: {format_float(representative_leaf_feature.get('spot_density_proxy'))}" if args.include_features else "",
            f"warnings: {', '.join(sorted(set(qc_flags))) or 'none'}",
        ])

        top_row = np.hstack([
            fit_panel(image, 480, 360, "Original", args.font_scale),
            fit_panel(fruit_overlay, 480, 360, "Fruit Overlay", args.font_scale),
            fit_panel(leaf_overlay, 480, 360, "Leaf Overlay", args.font_scale),
            text_block(summary_lines, 500, 360, args.font_scale),
        ])
        fruit_thumbs = [row.get("tight_image_path") or row.get("tight_crop_path") for row in sam_rows[:3]]
        leaf_thumbs = [row.get("tight_crop_path") for row in leaf_image_rows[:3]]
        bottom_row = np.hstack([
            thumbnail_strip(fruit_thumbs, 720, 180, "Fruit ROIs", args.font_scale),
            thumbnail_strip(leaf_thumbs, 720, 180, "Leaf ROIs", args.font_scale),
            text_block([f"sam_rows: {len(sam_rows)}", f"yolo_rows: {len(yolo_rows)}", f"leaf_patches: {sum(len(patches_by_roi.get(str(row.get('roi_id') or ''), [])) for row in leaf_image_rows)}"], 500, 180, args.font_scale),
        ])
        qc_image = np.vstack([top_row, bottom_row])
        qc_path = args.output_dir / f"{image_id}_qc.png"
        cv2.imwrite(str(qc_path), qc_image)
        if args.save_overlays:
            cv2.imwrite(str(args.output_dir / "fruit_overlays" / f"{image_id}_fruit.png"), fruit_overlay)
            cv2.imwrite(str(args.output_dir / "leaf_overlays" / f"{image_id}_leaf.png"), leaf_overlay)

        summary_rows.append({
            "image_id": image_id,
            "source_image_path": str(image_path),
            "qc_image_path": str(qc_path),
            "fruit_roi_count": fruit_count,
            "leaf_roi_count": leaf_roi_count,
            "fruit_classes_detected": "|".join(f"{name}:{count}" for name, count in sorted(fruit_classes.items())),
            "top_leaf_anomaly_score": "" if top_leaf_anomaly is None else f"{top_leaf_anomaly:.6f}",
            "leaf_area": format_float(representative_leaf_feature.get('morph_area') or representative_leaf_feature.get('area'), 1),
            "leaf_aspect_ratio": format_float(representative_leaf_feature.get('aspect_ratio')),
            "leaf_solidity": format_float(representative_leaf_feature.get('solidity')),
            "leaf_contour_roughness": format_float(representative_leaf_feature.get('contour_roughness') or representative_leaf_feature.get('contour_roughness_proxy')),
            "leaf_patchiness_score": format_float(representative_leaf_feature.get('patchiness_score')),
            "leaf_spot_density_proxy": format_float(representative_leaf_feature.get('spot_density_proxy')),
            "qc_flags": "|".join(sorted(set(qc_flags))),
        })

    summary_csv = args.output_dir / "qc_summary.csv"
    summary_jsonl = args.output_dir / "qc_summary.jsonl"
    if summary_rows:
        with summary_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        with summary_jsonl.open("w", encoding="utf-8") as handle:
            for row in summary_rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    else:
        summary_csv.write_text("", encoding="utf-8")
        summary_jsonl.write_text("", encoding="utf-8")

    print(json.dumps({
        "image_count": len(summary_rows),
        "output_dir": str(args.output_dir),
        "summary_csv": str(summary_csv),
        "summary_jsonl": str(summary_jsonl),
    }, indent=2))


if __name__ == "__main__":
    main()
