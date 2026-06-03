#!/usr/bin/env python3
"""Strict leaf ROI contract helpers for local triage and selective escalation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from artifact_paths import ImageArtifactPaths
from case_artifact_utils import feature_subset, load_case_sidecars, load_leaf_artifacts, safe_float, safe_int, top_leaf_anomaly

CONTRACT_VERSION = "chimera.leaf_roi.v1"


def _read_bbox(row: Dict[str, object]) -> List[int]:
    raw_bbox = row.get("bbox_xyxy")
    if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
        return [safe_int(value) for value in raw_bbox]
    if isinstance(raw_bbox, str) and raw_bbox.strip():
        try:
            parsed = json.loads(raw_bbox)
            if isinstance(parsed, list) and len(parsed) == 4:
                return [safe_int(value) for value in parsed]
        except json.JSONDecodeError:
            pass
    return [
        safe_int(row.get("bbox_left")),
        safe_int(row.get("bbox_top")),
        safe_int(row.get("bbox_right")),
        safe_int(row.get("bbox_bottom")),
    ]


def _coerce_path(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return text.replace("/mnt/d/Chimera_Inspect/", "/mnt/d/Chimera-Inspect/")


def _top_neighbor_ids(anomaly_row: Dict[str, object], limit: int = 3) -> List[str]:
    neighbors = anomaly_row.get("nearest_neighbors")
    if not isinstance(neighbors, list):
        return []
    out: List[str] = []
    for item in neighbors[:limit]:
        if isinstance(item, dict):
            roi_id = str(item.get("roi_id") or "").strip()
            if roi_id:
                out.append(roi_id)
    return out


def build_leaf_roi_entry(
    roi_row: Dict[str, object],
    feature_row: Optional[Dict[str, object]],
    patch_rows: Iterable[Dict[str, object]],
    anomaly_row: Optional[Dict[str, object]],
) -> Dict[str, object]:
    bbox = _read_bbox(roi_row)
    patch_rows = list(patch_rows)
    anomaly_row = anomaly_row or {}
    return {
        "roi_id": str(roi_row.get("roi_id") or ""),
        "roi_kind": "leaf",
        "image_id": str(roi_row.get("image_id") or ""),
        "task_type": str(roi_row.get("task_type") or "leaf_sign"),
        "class_name": str(roi_row.get("class_name") or "leaf"),
        "source_tag": str(roi_row.get("source_tag") or ""),
        "bbox_xyxy": bbox,
        "pixel_area": safe_float(roi_row.get("pixel_area") or roi_row.get("area"), 0.0),
        "tight_crop_path": _coerce_path(roi_row.get("tight_crop_path")),
        "context_crop_path": _coerce_path(roi_row.get("context_crop_path") or roi_row.get("context_path")),
        "tight_mask_path": _coerce_path(roi_row.get("tight_mask_path")),
        "context_mask_path": _coerce_path(roi_row.get("context_mask_path")),
        "mask_path": _coerce_path(roi_row.get("mask_path")),
        "overlay_path": _coerce_path(roi_row.get("overlay_path")),
        "patch_count": len(patch_rows),
        "anomaly_score": safe_float(anomaly_row.get("anomaly_score"), 0.0),
        "centroid_distance": safe_float(anomaly_row.get("centroid_distance"), 0.0),
        "knn_distance": safe_float(anomaly_row.get("knn_distance"), 0.0),
        "nearest_neighbor_ids": _top_neighbor_ids(anomaly_row),
        "feature_summary": feature_subset(feature_row),
    }


def build_leaf_roi_contract(
    row: Dict[str, str],
    paths: ImageArtifactPaths,
    *,
    quality_row: Optional[Dict[str, str]] = None,
    max_rois: int = 12,
) -> Dict[str, object]:
    leaf = load_leaf_artifacts(paths)
    sidecars = load_case_sidecars(paths)
    qc_flags = []
    if quality_row and quality_row.get("qc_flags"):
        qc_flags = [flag for flag in str(quality_row.get("qc_flags")).split("|") if flag]
    rois = [
        build_leaf_roi_entry(
            roi_row,
            leaf["feature_by_roi"].get(str(roi_row.get("roi_id") or "")),
            leaf["patches_by_roi"].get(str(roi_row.get("roi_id") or ""), []),
            leaf["anomaly_by_roi"].get(str(roi_row.get("roi_id") or "")),
        )
        for roi_row in leaf["roi_rows"][:max_rois]
    ]
    rois.sort(
        key=lambda item: (
            safe_float(item.get("anomaly_score"), 0.0),
            safe_float(item.get("feature_summary", {}).get("patchiness_score"), 0.0),
            safe_float(item.get("pixel_area"), 0.0),
        ),
        reverse=True,
    )
    top_anomaly = top_leaf_anomaly(leaf["anomaly_by_roi"])
    qc_summary = sidecars.get("qc_summary") or {}
    qc_panel_path = str(qc_summary.get("qc_image_path") or "")
    source_image_path = str(row.get("image_path") or "")
    return {
        "contract_version": CONTRACT_VERSION,
        "image": {
            "image_id": row["image_id"],
            "image_name": row["image_name"],
            "batch_id": row["batch_id"],
            "image_path": source_image_path,
        },
        "leaf_summary": {
            "leaf_roi_count": len(leaf["roi_rows"]),
            "feature_row_count": len(leaf["feature_rows"]),
            "patch_candidate_count": len(leaf["patch_rows"]),
            "top_leaf_anomaly_score": safe_float(top_anomaly.get("anomaly_score"), 0.0) if top_anomaly else 0.0,
            "top_leaf_roi_id": str(top_anomaly.get("roi_id") or "") if top_anomaly else "",
        },
        "qc": {
            "qc_panel_path": qc_panel_path,
            "qc_flags": sorted(set(qc_flags)),
            "qc_summary_path": str(paths.summary_path("qc")),
        },
        "triage_targets": [item["roi_id"] for item in rois[: min(6, len(rois))]],
        "rois": rois,
        "evidence_refs": {
            "leaf_summary_path": str(paths.summary_path("leaf")),
            "dino_summary_path": str(paths.summary_path("dino")),
            "leaf_anomaly_path": str(paths.dino_dir / "leaf_sign" / "leaf_sign_anomaly_scores.json"),
            "existing_reasoning_summary_path": str(paths.summary_path("vllm")) if paths.summary_path("vllm").exists() else "",
        },
    }


def choose_leaf_image_for_local_triage(contract: Dict[str, object]) -> str:
    qc_panel_path = str(((contract.get("qc") or {}).get("qc_panel_path")) or "")
    if qc_panel_path and Path(qc_panel_path).exists():
        return qc_panel_path
    rois = list(contract.get("rois") or [])
    for roi in rois:
        candidate = str(roi.get("context_crop_path") or roi.get("tight_crop_path") or "")
        if candidate and Path(candidate).exists():
            return candidate
    return str(((contract.get("image") or {}).get("image_path")) or "")


def choose_leaf_images_for_escalation(contract: Dict[str, object], max_images: int = 4) -> List[str]:
    image_paths: List[str] = []
    qc_panel_path = str(((contract.get("qc") or {}).get("qc_panel_path")) or "")
    if qc_panel_path and Path(qc_panel_path).exists():
        image_paths.append(qc_panel_path)
    for roi in list(contract.get("rois") or []):
        for key in ("context_crop_path", "tight_crop_path", "overlay_path"):
            candidate = str(roi.get(key) or "")
            if candidate and Path(candidate).exists() and candidate not in image_paths:
                image_paths.append(candidate)
                break
        if len(image_paths) >= max_images:
            break
    if not image_paths:
        source_image = str(((contract.get("image") or {}).get("image_path")) or "")
        if source_image and Path(source_image).exists():
            image_paths.append(source_image)
    return image_paths[:max_images]
