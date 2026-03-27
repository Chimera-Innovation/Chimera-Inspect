#!/usr/bin/env python3
"""
Extract conservative patch and spot candidates inside exported leaf ROIs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np


VALID_SUFFIXES = {".csv", ".json", ".jsonl"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaf-roi-manifest", required=True, type=Path)
    parser.add_argument("--leaf-features-csv", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-patch-area", type=int, default=12)
    parser.add_argument("--max-patch-area-frac", type=float, default=0.05)
    parser.add_argument("--score-percentile", type=float, default=96.0)
    parser.add_argument("--min-score", type=float, default=1.4)
    parser.add_argument("--local-sigma", type=float, default=4.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--print-samples", type=int, default=3)
    return parser


def load_rows(path: Path) -> List[Dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix not in VALID_SUFFIXES:
        raise ValueError(f"Unsupported manifest suffix: {path}")
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected list in {path}")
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


def save_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def first_path(row: Dict[str, object], *keys: str) -> Optional[Path]:
    for key in keys:
        text = str(row.get(key) or "").strip()
        if text:
            return Path(text)
    return None


def load_mask(mask_path: Path, target_shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != target_shape:
        mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def load_feature_map(path: Optional[Path]) -> Dict[str, Dict[str, object]]:
    if path is None or not path.exists():
        return {}
    rows = load_rows(path)
    return {str(row.get("roi_id") or ""): row for row in rows}


def candidate_score_map(image: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    green = image[:, :, 1].astype(np.float32)
    local_gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    local_green = cv2.GaussianBlur(green, (0, 0), sigmaX=sigma, sigmaY=sigma)
    gray_residual = gray - local_gray
    green_residual = green - local_green
    variance_map = cv2.GaussianBlur((gray - gray.mean()) ** 2, (0, 0), sigmaX=sigma, sigmaY=sigma)

    mask_bool = mask > 0
    gray_scale = float(gray_residual[mask_bool].std()) if np.any(mask_bool) else 0.0
    green_scale = float(green_residual[mask_bool].std()) if np.any(mask_bool) else 0.0
    var_scale = float(variance_map[mask_bool].mean()) if np.any(mask_bool) else 0.0
    gray_scale = gray_scale if gray_scale > 1e-6 else 1.0
    green_scale = green_scale if green_scale > 1e-6 else 1.0
    var_scale = var_scale if var_scale > 1e-6 else 1.0

    dark_score = np.clip((-gray_residual) / gray_scale, 0.0, None)
    bright_score = np.clip(gray_residual / gray_scale, 0.0, None)
    color_score = np.abs(green_residual) / green_scale
    texture_score = variance_map / var_scale
    score = np.maximum.reduce([dark_score, bright_score, 0.8 * color_score, 0.45 * texture_score])
    score *= mask.astype(np.float32)
    return score, gray_residual, green_residual


def patch_type(gray_residual_mean: float, green_residual_mean: float) -> str:
    if gray_residual_mean < -0.5:
        return "dark_spot"
    if gray_residual_mean > 0.5:
        return "bright_spot"
    if abs(green_residual_mean) > 0.5:
        return "patch"
    return "unknown"


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = args.output_dir / "patch_crops"
    mask_dir = args.output_dir / "patch_masks"
    overlay_dir = args.output_dir / "overlays"
    patch_rows_dir = args.output_dir / "patch_rows"
    for path in (patch_dir, mask_dir, overlay_dir, patch_rows_dir):
        path.mkdir(parents=True, exist_ok=True)

    roi_rows = load_rows(args.leaf_roi_manifest)
    if args.limit is not None:
        roi_rows = roi_rows[: args.limit]
    feature_map = load_feature_map(args.leaf_features_csv)

    all_patch_rows: List[Dict[str, object]] = []
    skipped_missing = 0
    skipped_invalid = 0
    reused_existing = 0
    rois_with_patches = 0

    print(json.dumps({
        "leaf_roi_manifest": str(args.leaf_roi_manifest),
        "leaf_features_csv": str(args.leaf_features_csv) if args.leaf_features_csv else "",
        "output_dir": str(args.output_dir),
        "roi_count_planned": len(roi_rows),
        "save_overlays": bool(args.save_overlays),
    }, indent=2), flush=True)

    for index, row in enumerate(roi_rows, start=1):
        roi_id = str(row.get("roi_id") or "")
        per_roi_path = patch_rows_dir / f"{roi_id}.json"
        if args.skip_existing and per_roi_path.exists():
            patch_rows = json.loads(per_roi_path.read_text(encoding="utf-8"))
            all_patch_rows.extend(patch_rows)
            reused_existing += 1
            if patch_rows:
                rois_with_patches += 1
            continue

        image_path = first_path(row, "tight_crop_path", "context_crop_path")
        mask_path = first_path(row, "mask_path", "tight_mask_path", "context_mask_path")
        if image_path is None or mask_path is None:
            skipped_missing += 1
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            skipped_missing += 1
            continue
        try:
            mask = load_mask(mask_path, image.shape[:2])
        except FileNotFoundError:
            skipped_missing += 1
            continue
        leaf_area = int(mask.sum())
        if leaf_area <= 0:
            skipped_invalid += 1
            continue

        score_map, gray_residual, green_residual = candidate_score_map(image, mask, args.local_sigma)
        mask_bool = mask > 0
        masked_scores = score_map[mask_bool]
        if masked_scores.size == 0:
            skipped_invalid += 1
            continue
        threshold = max(float(np.percentile(masked_scores, args.score_percentile)), args.min_score)
        binary = ((score_map >= threshold) & mask_bool).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        max_patch_area = max(args.min_patch_area + 1, int(round(leaf_area * args.max_patch_area_frac)))
        patch_rows: List[Dict[str, object]] = []
        overlay = image.copy()
        feature_row = feature_map.get(roi_id, {})

        for component_id in range(1, component_count):
            area = int(stats[component_id, cv2.CC_STAT_AREA])
            if area < args.min_patch_area or area > max_patch_area:
                continue
            left = int(stats[component_id, cv2.CC_STAT_LEFT])
            top = int(stats[component_id, cv2.CC_STAT_TOP])
            width = int(stats[component_id, cv2.CC_STAT_WIDTH])
            height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
            right = left + width
            bottom = top + height
            patch_mask = (labels == component_id).astype(np.uint8)
            patch_score = float(score_map[patch_mask > 0].mean()) if np.any(patch_mask > 0) else 0.0
            gray_mean = float(gray_residual[patch_mask > 0].mean()) if np.any(patch_mask > 0) else 0.0
            green_mean = float(green_residual[patch_mask > 0].mean()) if np.any(patch_mask > 0) else 0.0
            patch_kind = patch_type(gray_mean, green_mean)
            patch_id = f"{roi_id}_patch_{len(patch_rows) + 1:03d}"

            patch_crop_path = patch_dir / f"{patch_id}.png"
            patch_mask_path = mask_dir / f"{patch_id}.png"
            patch_crop = image[top:bottom, left:right]
            patch_mask_crop = (patch_mask[top:bottom, left:right] * 255).astype(np.uint8)
            cv2.imwrite(str(patch_crop_path), patch_crop)
            cv2.imwrite(str(patch_mask_path), patch_mask_crop)

            color = (0, 0, 255) if patch_kind == "dark_spot" else (0, 255, 255) if patch_kind == "bright_spot" else (255, 128, 0)
            cv2.rectangle(overlay, (left, top), (right - 1, bottom - 1), color, 2)
            cv2.putText(overlay, patch_kind, (left, max(14, top + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

            patch_rows.append({
                "parent_roi_id": roi_id,
                "patch_id": patch_id,
                "task_type": "leaf_sign_patch_candidate",
                "patch_bbox_xyxy": json.dumps([left, top, right, bottom], ensure_ascii=True),
                "patch_left": left,
                "patch_top": top,
                "patch_right": right,
                "patch_bottom": bottom,
                "patch_area": area,
                "patch_area_fraction": float(area / max(leaf_area, 1)),
                "patch_score": patch_score,
                "patch_type_proxy": patch_kind,
                "patch_crop_path": str(patch_crop_path),
                "patch_mask_path": str(patch_mask_path),
                "parent_tight_crop_path": str(image_path),
                "parent_mask_path": str(mask_path),
                "feature_json_path": str(feature_row.get("feature_json_path") or ""),
                "parent_feature_summary": json.dumps({
                    "patchiness_score": feature_row.get("patchiness_score"),
                    "edge_discoloration_proxy": feature_row.get("edge_discoloration_proxy"),
                    "spot_density_proxy": feature_row.get("spot_density_proxy"),
                }, ensure_ascii=True),
                "patch_row_path": str(per_roi_path),
            })

        overlay_path = overlay_dir / f"{roi_id}.png"
        if args.save_overlays:
            cv2.imwrite(str(overlay_path), overlay)
        for patch_row in patch_rows:
            patch_row["overlay_path"] = str(overlay_path) if args.save_overlays else ""

        per_roi_path.write_text(json.dumps(patch_rows, indent=2), encoding="utf-8")
        all_patch_rows.extend(patch_rows)
        if patch_rows:
            rois_with_patches += 1

        if args.progress_every > 0 and (index == 1 or index == len(roi_rows) or index % args.progress_every == 0):
            print(json.dumps({
                "progress_roi": index,
                "roi_total": len(roi_rows),
                "patch_rows": len(all_patch_rows),
                "rois_with_patches": rois_with_patches,
                "skipped_missing": skipped_missing,
                "skipped_invalid": skipped_invalid,
                "reused_existing": reused_existing,
            }), flush=True)

    manifest_csv = args.output_dir / "leaf_patch_candidates.csv"
    manifest_json = args.output_dir / "leaf_patch_candidates.json"
    summary_json = args.output_dir / "leaf_patch_candidates_summary.json"
    save_csv(manifest_csv, all_patch_rows)
    manifest_json.write_text(json.dumps(all_patch_rows, indent=2), encoding="utf-8")

    summary = {
        "leaf_roi_manifest": str(args.leaf_roi_manifest),
        "output_dir": str(args.output_dir),
        "input_rois": len(roi_rows),
        "patch_count": len(all_patch_rows),
        "rois_with_patches": rois_with_patches,
        "skipped_missing": skipped_missing,
        "skipped_invalid": skipped_invalid,
        "reused_existing": reused_existing,
        "manifest_csv": str(manifest_csv),
        "manifest_json": str(manifest_json),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    for patch_row in all_patch_rows[: max(0, args.print_samples)]:
        print(json.dumps(patch_row, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_json={manifest_json}")
    print(f"summary_json={summary_json}")


if __name__ == "__main__":
    main()
