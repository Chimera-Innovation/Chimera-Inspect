#!/usr/bin/env python3
"""Summarize leaf-signal quality, completeness, and QC flags across batch artifacts."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from artifact_paths import ImageArtifactPaths
from case_artifact_utils import (
    compact_float,
    load_leaf_artifacts,
    safe_float,
    safe_int,
    selected_manifest_rows,
    write_csv_rows,
    write_json,
)

FEATURE_KEYS = [
    'pixel_area',
    'aspect_ratio',
    'solidity',
    'contour_roughness',
    'rgb_g_mean',
    'rgb_g_std',
    'hsv_h_mean',
    'hsv_s_std',
    'lab_a_mean',
    'lab_b_mean',
    'patchiness_score',
    'spot_density_proxy',
    'edge_discoloration_proxy',
    'abnormal_color_fraction',
]
OUTLIER_KEYS = [
    'aspect_ratio',
    'solidity',
    'contour_roughness',
    'patchiness_score',
    'spot_density_proxy',
    'abnormal_color_fraction',
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-csv', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--batch-id', default=None)
    parser.add_argument('--image-id-filter', default=None)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--tiny-leaf-area', type=int, default=2048)
    parser.add_argument('--uniform-std-threshold', type=float, default=3.0)
    parser.add_argument('--min-mask-pixels', type=int, default=32)
    parser.add_argument('--contamination-extent-threshold', type=float, default=0.2)
    parser.add_argument('--contamination-density-threshold', type=float, default=0.2)
    parser.add_argument('--outlier-z-threshold', type=float, default=4.0)
    return parser


def load_mask_nonzero(mask_path: Path) -> int:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        return 0
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    return int(np.count_nonzero(mask))


def robust_zscores(values: List[float]) -> List[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float32)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    if mad <= 1e-6:
        return [0.0 for _ in values]
    return [0.6745 * float(v - median) / mad for v in arr]


def main() -> None:
    args = build_parser().parse_args()
    rows = selected_manifest_rows(args.manifest_csv, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_image: List[Dict[str, object]] = []
    feature_missing = Counter()
    flag_counts = Counter()
    per_roi_outlier_values: Dict[str, List[tuple[str, float]]] = defaultdict(list)
    roi_records: List[Dict[str, object]] = []

    total_rois = 0
    valid_masks = 0
    non_empty_features = 0
    rois_with_patches = 0

    for row in rows:
        paths = ImageArtifactPaths(args.output_root, row['image_id'], row['image_name'])
        leaf = load_leaf_artifacts(paths)
        roi_rows = leaf['roi_rows']
        feature_by_roi = leaf['feature_by_roi']
        patches_by_roi = leaf['patches_by_roi']
        anomaly_by_roi = leaf['anomaly_by_roi']

        image_flags: List[str] = []
        image_patch_count = 0
        image_valid_masks = 0
        image_feature_rows = 0
        top_anomaly = 0.0

        for roi_row in roi_rows:
            total_rois += 1
            roi_id = str(roi_row.get('roi_id') or '')
            mask_path = Path(str(roi_row.get('mask_path') or roi_row.get('tight_mask_path') or ''))
            feature_row = feature_by_roi.get(roi_id)
            patch_rows = patches_by_roi.get(roi_id, [])
            anomaly_row = anomaly_by_roi.get(roi_id, {})
            top_anomaly = max(top_anomaly, safe_float(anomaly_row.get('anomaly_score')))

            roi_flags: List[str] = []
            nonzero = load_mask_nonzero(mask_path) if mask_path.exists() else 0
            if nonzero >= args.min_mask_pixels:
                valid_masks += 1
                image_valid_masks += 1
            else:
                roi_flags.append('empty_leaf_mask')

            pixel_area = safe_int(roi_row.get('pixel_area') or roi_row.get('area'))
            if pixel_area < args.tiny_leaf_area:
                roi_flags.append('tiny_leaf_roi')

            bbox_area = max(1, safe_int(roi_row.get('bbox_width')) * safe_int(roi_row.get('bbox_height')))
            mask_density = float(pixel_area) / float(bbox_area)
            extent = safe_float(roi_row.get('extent'))
            if extent < args.contamination_extent_threshold or mask_density < args.contamination_density_threshold:
                roi_flags.append('mask_background_contamination_risk')

            if feature_row:
                non_empty_features += 1
                image_feature_rows += 1
                for key in FEATURE_KEYS:
                    if feature_row.get(key) in (None, ''):
                        feature_missing[key] += 1
                uniform_std = max(
                    safe_float(feature_row.get('rgb_r_std')),
                    safe_float(feature_row.get('rgb_g_std')),
                    safe_float(feature_row.get('rgb_b_std')),
                    safe_float(feature_row.get('hsv_s_std')),
                    safe_float(feature_row.get('lab_a_std')),
                )
                if uniform_std <= args.uniform_std_threshold:
                    roi_flags.append('suspiciously_uniform_color_stats')
                for key in OUTLIER_KEYS:
                    value = safe_float(feature_row.get(key), default=float('nan'))
                    if not math.isnan(value):
                        per_roi_outlier_values[key].append((roi_id, value))
            else:
                roi_flags.append('missing_feature_row')
                for key in FEATURE_KEYS:
                    feature_missing[key] += 1

            if patch_rows:
                rois_with_patches += 1
                image_patch_count += len(patch_rows)
            else:
                roi_flags.append('no_patch_candidates')

            for flag in roi_flags:
                flag_counts[flag] += 1
            roi_records.append({
                'image_id': row['image_id'],
                'roi_id': roi_id,
                'flags': roi_flags,
            })
            if roi_flags:
                image_flags.extend(roi_flags)

        by_image.append({
            'image_id': row['image_id'],
            'image_name': row['image_name'],
            'image_path': row['image_path'],
            'leaf_roi_count': len(roi_rows),
            'valid_mask_count': image_valid_masks,
            'valid_mask_fraction': compact_float(image_valid_masks / max(1, len(roi_rows))),
            'feature_row_count': image_feature_rows,
            'feature_row_fraction': compact_float(image_feature_rows / max(1, len(roi_rows))),
            'patch_candidate_count': image_patch_count,
            'patch_roi_fraction': compact_float(sum(1 for roi_row in roi_rows if patches_by_roi.get(str(roi_row.get('roi_id') or ''))) / max(1, len(roi_rows))),
            'top_leaf_anomaly_score': compact_float(top_anomaly, digits=6),
            'qc_flags': '|'.join(sorted(set(image_flags))),
            'qc_flag_count': len(set(image_flags)),
            'leaf_quality_summary_path': str(args.output_dir / 'leaf_signal_quality_summary.json'),
        })

    roi_outlier_flags = defaultdict(list)
    outlier_feature_counts = Counter()
    for key, values in per_roi_outlier_values.items():
        zscores = robust_zscores([value for _, value in values])
        for (roi_id, _value), zscore in zip(values, zscores):
            if abs(zscore) >= args.outlier_z_threshold:
                roi_outlier_flags[roi_id].append(f'outlier_{key}')
                outlier_feature_counts[key] += 1
    for roi_row in roi_records:
        extra = roi_outlier_flags.get(roi_row['roi_id'], [])
        if extra:
            roi_row['flags'].extend(extra)
            for flag in extra:
                flag_counts[flag] += 1
    image_flag_lookup: Dict[str, set[str]] = defaultdict(set)
    image_outlier_counts = Counter()
    for roi_row in roi_records:
        for flag in roi_row['flags']:
            image_flag_lookup[str(roi_row['image_id'])].add(flag)
            if flag.startswith('outlier_'):
                image_outlier_counts[str(roi_row['image_id'])] += 1
    for image_row in by_image:
        all_flags = sorted(image_flag_lookup.get(str(image_row['image_id']), set()))
        image_row['qc_flags'] = '|'.join(all_flags)
        image_row['qc_flag_count'] = len(all_flags)
        image_row['outlier_feature_count'] = image_outlier_counts[str(image_row['image_id'])]

    summary = {
        'images_considered': len(rows),
        'images_with_leaf_rois': sum(1 for row in by_image if int(row['leaf_roi_count']) > 0),
        'total_leaf_rois': total_rois,
        'valid_mask_fraction': compact_float(valid_masks / max(1, total_rois), digits=6),
        'non_empty_feature_row_fraction': compact_float(non_empty_features / max(1, total_rois), digits=6),
        'patch_candidate_fraction': compact_float(rois_with_patches / max(1, total_rois), digits=6),
        'feature_missingness_rates': {key: compact_float(feature_missing[key] / max(1, total_rois), digits=6) for key in FEATURE_KEYS},
        'qc_flag_counts': dict(sorted(flag_counts.items())),
        'outlier_feature_counts': dict(sorted(outlier_feature_counts.items())),
        'flagged_image_count': sum(1 for row in by_image if int(row['qc_flag_count']) > 0),
        'output_csv': str(args.output_dir / 'leaf_signal_quality_by_image.csv'),
    }

    write_csv_rows(args.output_dir / 'leaf_signal_quality_by_image.csv', by_image)
    write_json(args.output_dir / 'leaf_signal_quality_summary.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
