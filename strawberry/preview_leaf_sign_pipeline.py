#!/usr/bin/env python3
"""
Preview the leaf-sign pipeline outputs for human QA.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np


VALID_SUFFIXES = {".csv", ".json", ".jsonl"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaf-manifest", required=True, type=Path)
    parser.add_argument("--feature-csv", type=Path, default=None)
    parser.add_argument("--patch-manifest", type=Path, default=None)
    parser.add_argument("--anomaly-report", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    return parser


def load_rows(path: Optional[Path]) -> List[Dict[str, object]]:
    if path is None:
        return []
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


def feature_map(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    return {str(row.get("roi_id") or ""): row for row in rows}


def patch_map(rows: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("parent_roi_id") or "")].append(row)
    return grouped


def anomaly_map(path: Optional[Path]) -> Dict[str, Dict[str, object]]:
    rows = load_rows(path)
    return {str(row.get("roi_id") or ""): row for row in rows}


def read_image(path_text: str) -> Optional[np.ndarray]:
    if not path_text:
        return None
    image = cv2.imread(path_text, cv2.IMREAD_COLOR)
    return image


def read_mask(path_text: str, shape: tuple[int, int]) -> Optional[np.ndarray]:
    if not path_text:
        return None
    mask = cv2.imread(path_text, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def fit_panel(image: np.ndarray, size: int = 320) -> np.ndarray:
    if image is None:
        return np.full((size, size, 3), 255, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    resized = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def draw_title(panel: np.ndarray, title: str) -> np.ndarray:
    output = panel.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1] - 1, 28), (245, 245, 245), -1)
    cv2.putText(output, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return output


def text_block(lines: List[str], width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    y = 24
    for line in lines:
        cv2.putText(canvas, line[:120], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        y += 22
        if y > height - 8:
            break
    return canvas


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = load_rows(args.leaf_manifest)
    rng = random.Random(args.seed)
    rng.shuffle(manifest_rows)
    manifest_rows = manifest_rows[: args.sample_count]

    features = feature_map(load_rows(args.feature_csv))
    patches = patch_map(load_rows(args.patch_manifest))
    anomalies = anomaly_map(args.anomaly_report)

    generated: List[str] = []
    for row in manifest_rows:
        roi_id = str(row.get("roi_id") or "")
        tight_image = read_image(str(row.get("tight_crop_path") or ""))
        context_image = read_image(str(row.get("context_crop_path") or row.get("context_path") or ""))
        if tight_image is None:
            continue
        mask = read_mask(str(row.get("mask_path") or row.get("tight_mask_path") or ""), tight_image.shape[:2])
        feature_row = features.get(roi_id, {})
        patch_rows = patches.get(roi_id, [])
        anomaly_row = anomalies.get(roi_id, {})

        mask_panel = tight_image.copy()
        if mask is not None:
            mask_panel[mask > 0] = (0.6 * mask_panel[mask > 0] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)

        patch_panel = tight_image.copy()
        for patch in patch_rows:
            left = int(float(patch.get("patch_left") or 0))
            top = int(float(patch.get("patch_top") or 0))
            right = int(float(patch.get("patch_right") or 0))
            bottom = int(float(patch.get("patch_bottom") or 0))
            kind = str(patch.get("patch_type_proxy") or "patch")
            color = (0, 0, 255) if kind == "dark_spot" else (0, 255, 255) if kind == "bright_spot" else (255, 128, 0)
            cv2.rectangle(patch_panel, (left, top), (right - 1, bottom - 1), color, 2)
            cv2.putText(patch_panel, kind, (left, max(14, top + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        top_row = np.hstack([
            draw_title(fit_panel(tight_image), "Tight ROI"),
            draw_title(fit_panel(mask_panel), "Mask Overlay"),
            draw_title(fit_panel(context_image if context_image is not None else tight_image), "Context ROI"),
            draw_title(fit_panel(patch_panel), "Patch Candidates"),
        ])

        lines = [
            f"roi_id: {roi_id}",
            f"source_image: {row.get('source_image', '')}",
            f"pixel_area: {row.get('pixel_area', '')}",
            f"patch_count: {len(patch_rows)}",
            f"anomaly_score: {anomaly_row.get('anomaly_score', '')}",
            f"aspect_ratio: {feature_row.get('aspect_ratio', '')}",
            f"solidity: {feature_row.get('solidity', '')}",
            f"patchiness_score: {feature_row.get('patchiness_score', '')}",
            f"edge_discoloration_proxy: {feature_row.get('edge_discoloration_proxy', '')}",
            f"dark_blob_count: {feature_row.get('dark_blob_count', '')}",
            f"bright_blob_count: {feature_row.get('bright_blob_count', '')}",
            f"abnormal_color_fraction: {feature_row.get('abnormal_color_fraction', '')}",
        ]
        bottom = text_block(lines, width=top_row.shape[1], height=220)
        composite = np.vstack([top_row, bottom])
        output_path = args.output_dir / f"{roi_id}_preview.png"
        cv2.imwrite(str(output_path), composite)
        generated.append(str(output_path))

    summary_path = args.output_dir / "leaf_sign_preview_summary.json"
    summary = {
        "input_manifest": str(args.leaf_manifest),
        "preview_count": len(generated),
        "generated_previews": generated,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
