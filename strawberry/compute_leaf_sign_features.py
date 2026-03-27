#!/usr/bin/env python3
"""
Compute interpretable mask-aware leaf-sign features for exported leaf ROIs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np

from leaf_morphology import contour_features


VALID_SUFFIXES = {".csv", ".json", ".jsonl"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaf-roi-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--edge-band-frac", type=float, default=0.08)
    parser.add_argument("--local-sigma", type=float, default=5.0)
    parser.add_argument("--blob-z-threshold", type=float, default=1.35)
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


def save_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def first_path(row: Dict[str, object], *keys: str) -> Optional[Path]:
    for key in keys:
        text = str(row.get(key) or "").strip()
        if text:
            return Path(text)
    return None


def load_binary_mask(mask_path: Path, target_shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != target_shape:
        mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def odd_kernel_from_fraction(mask: np.ndarray, fraction: float) -> int:
    h, w = mask.shape[:2]
    size = max(3, int(round(min(h, w) * fraction)))
    if size % 2 == 0:
        size += 1
    return size


def safe_scalar(value: object) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def percentile_stats(values: np.ndarray, prefix: str) -> Dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_p10": 0.0,
            f"{prefix}_p50": 0.0,
            f"{prefix}_p90": 0.0,
        }
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_min": float(values.min()),
        f"{prefix}_max": float(values.max()),
        f"{prefix}_p10": float(np.percentile(values, 10)),
        f"{prefix}_p50": float(np.percentile(values, 50)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
    }


def color_channel_stats(image: np.ndarray, mask: np.ndarray, prefix: str, channels: List[str]) -> Dict[str, float]:
    values = image[mask > 0]
    out: Dict[str, float] = {}
    if values.size == 0:
        for channel in channels:
            out[f"{prefix}_{channel}_mean"] = 0.0
            out[f"{prefix}_{channel}_std"] = 0.0
        return out
    values = values.reshape(-1, len(channels)).astype(np.float32)
    for index, channel in enumerate(channels):
        channel_values = values[:, index]
        out[f"{prefix}_{channel}_mean"] = float(channel_values.mean())
        out[f"{prefix}_{channel}_std"] = float(channel_values.std())
    return out


def contour_from_mask(mask: np.ndarray) -> Optional[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def asymmetry_features(mask: np.ndarray) -> Dict[str, float]:
    ys, xs = np.where(mask > 0)
    area = float(len(xs))
    if area <= 0:
        return {"asymmetry_x": 0.0, "asymmetry_y": 0.0, "asymmetry_proxy": 0.0}
    cx = float(xs.mean())
    cy = float(ys.mean())
    left = float(np.sum(xs < cx))
    right = float(np.sum(xs >= cx))
    top = float(np.sum(ys < cy))
    bottom = float(np.sum(ys >= cy))
    asym_x = abs(left - right) / area
    asym_y = abs(top - bottom) / area
    return {
        "asymmetry_x": float(asym_x),
        "asymmetry_y": float(asym_y),
        "asymmetry_proxy": float((asym_x + asym_y) * 0.5),
    }


def edge_and_center_masks(mask: np.ndarray, edge_band_frac: float) -> tuple[np.ndarray, np.ndarray]:
    kernel_size = odd_kernel_from_fraction(mask, edge_band_frac)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    eroded = cv2.erode(mask, kernel, iterations=1)
    if int(eroded.sum()) == 0:
        center = mask.copy()
        edge = mask.copy()
    else:
        center = eroded
        edge = np.clip(mask - eroded, 0, 1).astype(np.uint8)
        if int(edge.sum()) == 0:
            edge = mask.copy()
    return edge, center


def local_variance(gray: np.ndarray, sigma: float) -> np.ndarray:
    mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    mean_sq = cv2.GaussianBlur(gray * gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(mean_sq - mean * mean, 0.0, None)


def component_count(binary: np.ndarray, min_area: int, max_area: int) -> tuple[int, int]:
    component_count, _labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    kept = 0
    kept_area = 0
    for component_id in range(1, component_count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        kept += 1
        kept_area += area
    return kept, kept_area


def masked_mean(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = image[mask > 0]
    if values.size == 0:
        channels = image.shape[2] if image.ndim == 3 else 1
        return np.zeros(channels, dtype=np.float32)
    channels = image.shape[2] if image.ndim == 3 else 1
    return values.reshape(-1, channels).mean(axis=0)


def compute_feature_row(row: Dict[str, object], args: argparse.Namespace, feature_json_path: Path) -> Dict[str, object]:
    roi_id = str(row.get("roi_id") or "")
    image_path = first_path(row, "tight_crop_path", "context_crop_path")
    mask_path = first_path(row, "mask_path", "tight_mask_path", "context_mask_path")
    if image_path is None or mask_path is None:
        raise FileNotFoundError(f"Missing crop or mask path for {roi_id}")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    mask = load_binary_mask(mask_path, image.shape[:2])
    if int(mask.sum()) == 0:
        raise ValueError(f"Empty mask for {roi_id}")

    contour = contour_from_mask(mask)
    if contour is None:
        raise ValueError(f"No contour found for {roi_id}")
    morph = contour_features(contour)
    asym = asymmetry_features(mask)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    green = image[:, :, 1].astype(np.float32)

    mask_bool = mask > 0
    edge_mask, center_mask = edge_and_center_masks(mask, args.edge_band_frac)
    variance_map = local_variance(gray, args.local_sigma)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)

    local_green = cv2.GaussianBlur(green, (0, 0), sigmaX=args.local_sigma, sigmaY=args.local_sigma)
    green_residual = green - local_green
    local_gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=args.local_sigma, sigmaY=args.local_sigma)
    gray_residual = gray - local_gray

    variance_values = variance_map[mask_bool]
    lap_values = np.abs(laplacian[mask_bool])
    green_residual_values = green_residual[mask_bool]
    gray_residual_values = gray_residual[mask_bool]

    residual_scale = float(gray_residual_values.std()) if gray_residual_values.size else 0.0
    residual_scale = residual_scale if residual_scale > 1e-6 else 1.0
    green_scale = float(green_residual_values.std()) if green_residual_values.size else 0.0
    green_scale = green_scale if green_scale > 1e-6 else 1.0

    dark_binary = ((gray_residual < (-args.blob_z_threshold * residual_scale)) & mask_bool).astype(np.uint8)
    bright_binary = ((gray_residual > (args.blob_z_threshold * residual_scale)) & mask_bool).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_binary = cv2.morphologyEx(dark_binary, cv2.MORPH_OPEN, kernel)
    bright_binary = cv2.morphologyEx(bright_binary, cv2.MORPH_OPEN, kernel)

    leaf_area = int(mask_bool.sum())
    min_blob_area = max(4, int(round(leaf_area * 0.0004)))
    max_blob_area = max(min_blob_area + 1, int(round(leaf_area * 0.05)))
    dark_blob_count, dark_blob_area = component_count(dark_binary, min_blob_area, max_blob_area)
    bright_blob_count, bright_blob_area = component_count(bright_binary, min_blob_area, max_blob_area)

    abnormal_green = (np.abs(green_residual) > (1.25 * green_scale)) & mask_bool
    abnormal_color_fraction = float(abnormal_green.sum() / max(leaf_area, 1))

    edge_rgb = masked_mean(rgb, edge_mask)
    center_rgb = masked_mean(rgb, center_mask)
    edge_hsv = masked_mean(hsv, edge_mask)
    center_hsv = masked_mean(hsv, center_mask)
    edge_lab = masked_mean(lab, edge_mask)
    center_lab = masked_mean(lab, center_mask)

    rgb_stats = color_channel_stats(rgb, mask, "rgb", ["r", "g", "b"])
    hsv_stats = color_channel_stats(hsv, mask, "hsv", ["h", "s", "v"])
    lab_stats = color_channel_stats(lab, mask, "lab", ["l", "a", "b"])
    patchiness_score = float(
        ((variance_map > np.percentile(variance_values, 85)) & mask_bool).sum() / max(leaf_area, 1)
    ) if variance_values.size else 0.0
    edge_discoloration_proxy = float(np.linalg.norm(edge_lab[1:] - center_lab[1:]))
    spot_density_proxy = float((dark_blob_count + bright_blob_count) / max(leaf_area / 10000.0, 1.0))

    features: Dict[str, object] = {
        "roi_id": roi_id,
        "task_type": "leaf_sign",
        "class_name": str(row.get("class_name") or "leaf"),
        "source_image": str(row.get("source_image") or row.get("source_image_path") or ""),
        "tight_crop_path": str(image_path),
        "mask_path": str(mask_path),
        "feature_json_path": str(feature_json_path),
        "pixel_area": int(row.get("pixel_area") or leaf_area),
        "morph_area": safe_scalar(morph.get("area")),
        "morph_perimeter": safe_scalar(morph.get("perimeter")),
        "bbox_width": safe_scalar(morph.get("bbox_width")),
        "bbox_height": safe_scalar(morph.get("bbox_height")),
        "aspect_ratio": safe_scalar(morph.get("aspect_ratio")),
        "solidity": safe_scalar(morph.get("solidity")),
        "extent": safe_scalar(morph.get("extent")),
        "convex_hull_ratio": safe_scalar(morph.get("convex_hull_area_ratio")),
        "eccentricity": safe_scalar(morph.get("eccentricity")),
        "contour_roughness": safe_scalar(morph.get("contour_roughness")),
        **asym,
        **rgb_stats,
        **hsv_stats,
        **lab_stats,
        **percentile_stats(green[mask_bool], "green"),
        **percentile_stats(variance_values, "local_variance"),
        "color_spread_rgb": float(np.mean([value for key, value in rgb_stats.items() if key.endswith("_std")])),
        "color_spread_hsv": float(np.mean([value for key, value in hsv_stats.items() if key.endswith("_std")])),
        "texture_roughness_proxy": float(lap_values.mean()) if lap_values.size else 0.0,
        "edge_center_rgb_diff": float(np.linalg.norm(edge_rgb - center_rgb)),
        "edge_center_hsv_diff": float(np.linalg.norm(edge_hsv - center_hsv)),
        "edge_green_diff": float(abs(float(edge_rgb[1]) - float(center_rgb[1]))),
        "dark_blob_count": int(dark_blob_count),
        "bright_blob_count": int(bright_blob_count),
        "dark_blob_area_fraction": float(dark_blob_area / max(leaf_area, 1)),
        "bright_blob_area_fraction": float(bright_blob_area / max(leaf_area, 1)),
        "patchiness_score": patchiness_score,
        "edge_discoloration_proxy": edge_discoloration_proxy,
        "spot_density_proxy": spot_density_proxy,
        "abnormal_color_fraction": abnormal_color_fraction,
    }
    return features


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_rows_dir = args.output_dir / "feature_rows"
    feature_rows_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.leaf_roi_manifest)
    if args.limit is not None:
        rows = rows[: args.limit]

    feature_rows: List[Dict[str, object]] = []
    skipped_missing = 0
    skipped_invalid = 0
    reused_existing = 0

    print(json.dumps({
        "leaf_roi_manifest": str(args.leaf_roi_manifest),
        "output_dir": str(args.output_dir),
        "roi_count_planned": len(rows),
        "skip_existing": bool(args.skip_existing),
    }, indent=2), flush=True)

    for index, row in enumerate(rows, start=1):
        roi_id = str(row.get("roi_id") or "")
        feature_json_path = feature_rows_dir / f"{roi_id}.json"
        if args.skip_existing and feature_json_path.exists():
            feature_row = json.loads(feature_json_path.read_text(encoding="utf-8"))
            feature_rows.append(feature_row)
            reused_existing += 1
        else:
            try:
                feature_row = compute_feature_row(row, args, feature_json_path)
            except FileNotFoundError:
                skipped_missing += 1
                continue
            except ValueError:
                skipped_invalid += 1
                continue
            feature_json_path.write_text(json.dumps(feature_row, indent=2), encoding="utf-8")
            feature_rows.append(feature_row)

        if args.progress_every > 0 and (index == 1 or index == len(rows) or index % args.progress_every == 0):
            print(json.dumps({
                "progress_roi": index,
                "roi_total": len(rows),
                "feature_rows": len(feature_rows),
                "skipped_missing": skipped_missing,
                "skipped_invalid": skipped_invalid,
                "reused_existing": reused_existing,
            }), flush=True)

    manifest_csv = args.output_dir / "leaf_sign_features.csv"
    manifest_jsonl = args.output_dir / "leaf_sign_features.jsonl"
    summary_json = args.output_dir / "leaf_sign_features_summary.json"
    save_csv(manifest_csv, feature_rows)
    save_jsonl(manifest_jsonl, feature_rows)

    summary = {
        "leaf_roi_manifest": str(args.leaf_roi_manifest),
        "output_dir": str(args.output_dir),
        "input_rows": len(rows),
        "feature_rows": len(feature_rows),
        "skipped_missing": skipped_missing,
        "skipped_invalid": skipped_invalid,
        "reused_existing": reused_existing,
        "manifest_csv": str(manifest_csv),
        "manifest_jsonl": str(manifest_jsonl),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    for feature_row in feature_rows[: max(0, args.print_samples)]:
        print(json.dumps(feature_row, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_jsonl={manifest_jsonl}")
    print(f"summary_json={summary_json}")


if __name__ == "__main__":
    main()
