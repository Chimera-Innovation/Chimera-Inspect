#!/usr/bin/env python3
"""Helpers for reading and summarizing per-image Chimera batch artifacts."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from artifact_paths import ImageArtifactPaths
from batch_utils import normalize_manifest_row, read_json, read_manifest_rows, select_manifest_rows


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8', newline='') as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + '\n')


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        if value in (None, ''):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: object, default: int = 0) -> int:
    try:
        if value in (None, ''):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def compact_float(value: object, digits: int = 4) -> float:
    return round(safe_float(value), digits)


def parse_listish(value: object) -> List[object]:
    if value in (None, ''):
        return []
    if isinstance(value, list):
        return value
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def selected_manifest_rows(manifest_csv: Path, *, batch_id: Optional[str] = None, image_id_filter: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, str]]:
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(manifest_csv)]
    return select_manifest_rows(rows, batch_id=batch_id, image_id_filter=image_id_filter, limit=limit)


def group_rows(rows: Iterable[Dict[str, object]], key: str) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key) or '')].append(dict(row))
    return dict(grouped)


def load_leaf_artifacts(paths: ImageArtifactPaths) -> Dict[str, object]:
    roi_rows = load_csv_rows(paths.leaf_dir / 'export' / 'leaf_roi_manifest.csv')
    feature_rows = load_csv_rows(paths.leaf_dir / 'features' / 'leaf_sign_features.csv')
    patch_rows = load_csv_rows(paths.leaf_dir / 'patches' / 'leaf_patch_candidates.csv')
    anomaly_rows = read_json(paths.dino_dir / 'leaf_sign' / 'leaf_sign_anomaly_scores.json', default=[])
    if not isinstance(anomaly_rows, list):
        anomaly_rows = []
    return {
        'roi_rows': roi_rows,
        'feature_rows': feature_rows,
        'feature_by_roi': {str(row.get('roi_id') or ''): row for row in feature_rows},
        'patch_rows': patch_rows,
        'patches_by_roi': group_rows(patch_rows, 'parent_roi_id'),
        'anomaly_rows': anomaly_rows,
        'anomaly_by_roi': {str(row.get('roi_id') or ''): row for row in anomaly_rows if isinstance(row, dict)},
        'leaf_summary': read_json(paths.summary_path('leaf'), default={}) or {},
    }


def load_fruit_artifacts(paths: ImageArtifactPaths) -> Dict[str, object]:
    fruit_rows = load_csv_rows(paths.dino_dir / 'fruit_manifest' / 'dinov2_roi_manifest.csv')
    return {
        'fruit_rows': fruit_rows,
        'fruit_by_class': group_rows(fruit_rows, 'class_name'),
        'yolo_summary': read_json(paths.summary_path('yolo'), default={}) or {},
        'sam_summary': read_json(paths.summary_path('sam'), default={}) or {},
        'dino_summary': read_json(paths.summary_path('dino'), default={}) or {},
    }


def load_case_sidecars(paths: ImageArtifactPaths) -> Dict[str, object]:
    return {
        'vllm_summary': read_json(paths.summary_path('vllm'), default={}) or {},
        'qc_summary': read_json(paths.summary_path('qc'), default={}) or {},
    }


def feature_subset(feature_row: Optional[Dict[str, object]]) -> Dict[str, object]:
    if not feature_row:
        return {}
    keys = [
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
    subset: Dict[str, object] = {}
    for key in keys:
        if key in feature_row and feature_row[key] not in (None, ''):
            value = feature_row[key]
            subset[key] = compact_float(value) if isinstance(value, (int, float, str)) else value
    return subset


def top_leaf_anomaly(anomaly_by_roi: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    rows = list(anomaly_by_roi.values())
    if not rows:
        return {}
    rows.sort(key=lambda row: safe_float(row.get('anomaly_score')), reverse=True)
    return rows[0]
