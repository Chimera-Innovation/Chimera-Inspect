#!/usr/bin/env python3
"""Render compact preview panels for flagged leaf-signal quality cases."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from artifact_paths import ImageArtifactPaths
from case_artifact_utils import load_leaf_artifacts, safe_float, selected_manifest_rows, write_json

PANEL_W = 420
PANEL_H = 280


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-csv', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--quality-csv', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--batch-id', default=None)
    parser.add_argument('--image-id-filter', default=None)
    parser.add_argument('--limit', type=int, default=12)
    parser.add_argument('--flagged-only', action='store_true')
    return parser


def read_quality_rows(path: Path) -> List[Dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    if image is None or image.size == 0:
        return canvas
    h, w = image.shape[:2]
    scale = min(width / max(1, w), height / max(1, h))
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
    y0 = (height - resized.shape[0]) // 2
    x0 = (width - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def text_block(lines: List[str], width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 252, dtype=np.uint8)
    y = 24
    for line in lines:
        cv2.putText(canvas, line[:72], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (25, 25, 25), 1, cv2.LINE_AA)
        y += 22
        if y >= height - 10:
            break
    return canvas


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = {row['image_id']: row for row in selected_manifest_rows(args.manifest_csv, batch_id=args.batch_id, image_id_filter=args.image_id_filter)}
    quality_rows = [row for row in read_quality_rows(args.quality_csv) if row.get('image_id') in manifest_rows]
    if args.flagged_only:
        quality_rows = [row for row in quality_rows if row.get('qc_flags')]
    quality_rows.sort(key=lambda row: (int(row.get('qc_flag_count') or '0'), safe_float(row.get('top_leaf_anomaly_score'))), reverse=True)
    quality_rows = quality_rows[:args.limit]

    outputs = []
    for row in quality_rows:
        manifest_row = manifest_rows[row['image_id']]
        paths = ImageArtifactPaths(args.output_root, manifest_row['image_id'], manifest_row['image_name'])
        leaf = load_leaf_artifacts(paths)

        source = cv2.imread(str(Path(manifest_row['image_path'])))
        first_overlay = None
        first_patch_overlay = None
        if leaf['roi_rows']:
            overlay_path = Path(str(leaf['roi_rows'][0].get('overlay_path') or ''))
            if overlay_path.exists():
                first_overlay = cv2.imread(str(overlay_path))
        if leaf['patch_rows']:
            patch_overlay = Path(str(leaf['patch_rows'][0].get('overlay_path') or ''))
            if patch_overlay.exists():
                first_patch_overlay = cv2.imread(str(patch_overlay))

        left = fit_image(source, PANEL_W, PANEL_H)
        middle = fit_image(first_overlay if first_overlay is not None else source, PANEL_W, PANEL_H)
        right = fit_image(first_patch_overlay if first_patch_overlay is not None else source, PANEL_W, PANEL_H)
        lines = [
            f"image_id: {row['image_id']}",
            f"leaf_roi_count: {row.get('leaf_roi_count')}",
            f"valid_mask_fraction: {row.get('valid_mask_fraction')}",
            f"feature_row_fraction: {row.get('feature_row_fraction')}",
            f"patch_candidate_count: {row.get('patch_candidate_count')}",
            f"top_leaf_anomaly_score: {row.get('top_leaf_anomaly_score')}",
            f"flags: {row.get('qc_flags') or 'none'}",
        ]
        summary = text_block(lines, PANEL_W * 3, 150)
        panel = np.vstack([np.hstack([left, middle, right]), summary])
        output_path = args.output_dir / f"{row['image_id']}_leaf_quality_preview.png"
        cv2.imwrite(str(output_path), panel)
        outputs.append({'image_id': row['image_id'], 'preview_path': str(output_path), 'qc_flags': row.get('qc_flags', '')})

    write_json(args.output_dir / 'leaf_signal_quality_preview_index.json', outputs)
    print({'preview_count': len(outputs), 'output_dir': str(args.output_dir)})


if __name__ == '__main__':
    main()
