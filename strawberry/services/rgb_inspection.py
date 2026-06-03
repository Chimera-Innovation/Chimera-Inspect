"""RGB-only strawberry field inspection heuristics.

This module intentionally avoids disease diagnosis. It turns one low-altitude
RGB image into visible inspection evidence: beds, plant clusters, gaps, weak
plants, brown/dead crown candidates, weed pressure, and concern zones.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from strawberry.services.case_store import CasePaths


def _utc_free_id(prefix: str, index: int) -> str:
    return f"{prefix}_{index:03d}"


def _bbox_points(left: float, top: float, right: float, bottom: float) -> List[List[float]]:
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _contour_polygon(contour: np.ndarray, epsilon_ratio: float = 0.01) -> List[List[float]]:
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
    return [[float(point[0][0]), float(point[0][1])] for point in approx]


def _mask_for_green(hsv: np.ndarray) -> np.ndarray:
    lower = np.array([28, 35, 35], dtype=np.uint8)
    upper = np.array([95, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return mask


def _mask_for_brown(hsv: np.ndarray) -> np.ndarray:
    # Brown/dead tissue tends to sit in orange-brown hues with moderate saturation.
    lower = np.array([5, 35, 25], dtype=np.uint8)
    upper = np.array([28, 220, 190], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def _canopy_components(green_mask: np.ndarray) -> List[Dict[str, Any]]:
    height, width = green_mask.shape[:2]
    cleaned = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(width * height)
    min_area = max(80.0, image_area * 0.000035)
    max_area = image_area * 0.035
    components: List[Dict[str, Any]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 4:
            continue
        bbox_area = float(max(1, w * h))
        fill_ratio = area / bbox_area
        elongation = max(w, h) / max(1, min(w, h))
        if fill_ratio < 0.08 or elongation > 9.0:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        components.append(
            {
                "contour": contour,
                "bbox_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                "centroid_xy": [float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"])],
                "area_pixels": area,
                "canopy_diameter_pixels": float((4.0 * area / np.pi) ** 0.5),
            }
        )
    return components


def _cluster_canopies_by_axis(components: List[Dict[str, Any]], axis: str, image_shape: Tuple[int, int]) -> List[List[Dict[str, Any]]]:
    if not components:
        return []
    height, width = image_shape
    axis_index = 0 if axis == "x" else 1
    length = width if axis == "x" else height
    diameters = [float(row.get("canopy_diameter_pixels", 0.0)) for row in components]
    median_diameter = float(np.median(diameters)) if diameters else 24.0
    max_gap = max(34.0, median_diameter * 2.2, length * 0.022)
    rows = sorted(components, key=lambda row: row["centroid_xy"][axis_index])

    clusters: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = [rows[0]]
    current_values = [float(rows[0]["centroid_xy"][axis_index])]
    for row in rows[1:]:
        value = float(row["centroid_xy"][axis_index])
        center = float(np.median(current_values))
        if abs(value - center) <= max_gap:
            current.append(row)
            current_values.append(value)
        else:
            clusters.append(current)
            current = [row]
            current_values = [value]
    clusters.append(current)
    return clusters


def _bed_from_canopy_cluster(cluster: List[Dict[str, Any]], axis: str, image_shape: Tuple[int, int], bed_index: int) -> Tuple[Dict[str, Any] | None, np.ndarray]:
    height, width = image_shape
    if len(cluster) < 3:
        return None, np.zeros((height, width), dtype=np.uint8)

    x1 = min(float(row["bbox_xyxy"][0]) for row in cluster)
    y1 = min(float(row["bbox_xyxy"][1]) for row in cluster)
    x2 = max(float(row["bbox_xyxy"][2]) for row in cluster)
    y2 = max(float(row["bbox_xyxy"][3]) for row in cluster)
    length_span = (y2 - y1) if axis == "x" else (x2 - x1)
    cross_span = (x2 - x1) if axis == "x" else (y2 - y1)
    if length_span < (height if axis == "x" else width) * 0.10:
        return None, np.zeros((height, width), dtype=np.uint8)

    canopy_area = sum(float(row["area_pixels"]) for row in cluster)
    median_diameter = float(np.median([row["canopy_diameter_pixels"] for row in cluster]))
    padding = max(12, int(median_diameter * 0.45))
    bed_mask = np.zeros((height, width), dtype=np.uint8)
    for row in cluster:
        left, top, right, bottom = [int(round(value)) for value in row["bbox_xyxy"]]
        cv2.rectangle(
            bed_mask,
            (max(0, left - padding), max(0, top - padding)),
            (min(width - 1, right + padding), min(height - 1, bottom + padding)),
            255,
            -1,
        )

    if axis == "x":
        close_kernel = np.ones((max(9, int(cross_span * 0.30)), max(31, int(length_span * 0.12))), np.uint8)
        orientation = "vertical"
    else:
        close_kernel = np.ones((max(31, int(length_span * 0.12)), max(9, int(cross_span * 0.30))), np.uint8)
        orientation = "horizontal"
    bed_mask = cv2.morphologyEx(bed_mask, cv2.MORPH_CLOSE, close_kernel)
    contours, _ = cv2.findContours(bed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, np.zeros((height, width), dtype=np.uint8)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area <= 0:
        return None, np.zeros((height, width), dtype=np.uint8)
    bx, by, bw, bh = cv2.boundingRect(contour)
    plant_density = len(cluster) / max(1.0, length_span / max(1.0, median_diameter * 1.8))
    canopy_area_ratio = canopy_area / max(1.0, area)
    if canopy_area_ratio < 0.012:
        return None, np.zeros((height, width), dtype=np.uint8)

    single_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(single_mask, [contour], -1, 255, thickness=-1)
    confidence = min(0.97, max(0.35, canopy_area_ratio * 9.0 + min(0.35, plant_density * 0.12)))
    bed = {
        "bed_id": _utc_free_id("bed", bed_index),
        "bbox_xyxy": [float(bx), float(by), float(bx + bw), float(by + bh)],
        "polygon": _contour_polygon(contour, 0.006),
        "area_pixels": area,
        "orientation": orientation,
        "plant_count": 0,
        "missing_gap_count": 0,
        "weak_plant_count": 0,
        "definition": "strawberry_plant_occupied_bed",
        "bed_detection_method": "aligned_canopy_clusters",
        "canopy_cluster_count": len(cluster),
        "canopy_area_ratio": round(float(canopy_area_ratio), 4),
        "plant_density_score": round(float(plant_density), 3),
        "ai_confidence": round(float(confidence), 3),
        "why_detected": "Aligned strawberry crown/canopy clusters with planting-line continuity; mulch-only regions are intentionally excluded.",
        "reject_reason": "",
    }
    return bed, single_mask


def _detect_beds_from_canopy(green_mask: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    height, width = green_mask.shape[:2]
    components = _canopy_components(green_mask)
    candidates_by_axis: Dict[str, List[List[Dict[str, Any]]]] = {"x": [], "y": []}
    for axis in ("x", "y"):
        for cluster in _cluster_canopies_by_axis(components, axis, (height, width)):
            if len(cluster) >= 3:
                candidates_by_axis[axis].append(cluster)

    def axis_alignment_score(axis: str, clusters: List[List[Dict[str, Any]]]) -> float:
        ratios = []
        for cluster in clusters:
            xs = [row["centroid_xy"][0] for row in cluster]
            ys = [row["centroid_xy"][1] for row in cluster]
            length_span = (max(ys) - min(ys)) if axis == "x" else (max(xs) - min(xs))
            cross_span = (max(xs) - min(xs)) if axis == "x" else (max(ys) - min(ys))
            if length_span <= 0 or cross_span <= 0:
                continue
            ratios.append((length_span / cross_span) * min(1.0, len(cluster) / 6.0))
        if not ratios:
            return 0.0
        return float(np.median(ratios)) + min(1.5, len(ratios) * 0.12)

    dominant_axis = "x" if axis_alignment_score("x", candidates_by_axis["x"]) >= axis_alignment_score("y", candidates_by_axis["y"]) else "y"
    candidates: List[Tuple[str, List[Dict[str, Any]]]] = [(dominant_axis, cluster) for cluster in candidates_by_axis[dominant_axis]]

    scored: List[Tuple[float, str, List[Dict[str, Any]]]] = []
    for axis, cluster in candidates:
        xs = [row["centroid_xy"][0] for row in cluster]
        ys = [row["centroid_xy"][1] for row in cluster]
        length_span = (max(ys) - min(ys)) if axis == "x" else (max(xs) - min(xs))
        image_length = height if axis == "x" else width
        continuity = length_span / max(1.0, float(image_length))
        score = len(cluster) * 0.7 + continuity * 4.0
        scored.append((score, axis, cluster))
    scored.sort(key=lambda row: row[0], reverse=True)

    used_centers: List[Tuple[float, float]] = []
    beds: List[Dict[str, Any]] = []
    bed_mask = np.zeros((height, width), dtype=np.uint8)
    for _, axis, cluster in scored:
        centers = [(float(row["centroid_xy"][0]), float(row["centroid_xy"][1])) for row in cluster]
        overlap = sum(1 for center in centers if any(abs(center[0] - used[0]) < 12 and abs(center[1] - used[1]) < 12 for used in used_centers))
        if overlap / max(1, len(centers)) > 0.35:
            continue
        bed, mask = _bed_from_canopy_cluster(cluster, axis, (height, width), len(beds) + 1)
        if bed is None:
            continue
        beds.append(bed)
        used_centers.extend(centers)
        bed_mask = cv2.bitwise_or(bed_mask, mask)

    beds.sort(key=lambda row: (row["bbox_xyxy"][0], row["bbox_xyxy"][1]))
    for index, bed in enumerate(beds, start=1):
        bed["bed_id"] = _utc_free_id("bed", index)
    return beds, bed_mask


def _detect_beds(image: np.ndarray, hsv: np.ndarray, green_mask: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    # Strawberry beds are inferred from repeated crown/canopy occupancy first.
    # Reflective mulch-only strips are not treated as planted beds.
    beds, bed_mask = _detect_beds_from_canopy(green_mask)
    return beds, bed_mask


def _detect_mulch_regions_legacy(image: np.ndarray, hsv: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    height, width = image.shape[:2]
    value = hsv[:, :, 2]
    saturation = hsv[:, :, 1]
    dark_threshold = max(45, int(np.percentile(value, 32)))
    dark = ((value <= min(115, dark_threshold + 35)) & (saturation <= 120)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))

    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    beds: List[Dict[str, Any]] = []
    bed_mask = np.zeros((height, width), dtype=np.uint8)
    min_area = width * height * 0.015

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if h < height * 0.18 and w < width * 0.18:
            continue
        elongation = max(w, h) / max(1, min(w, h))
        if elongation < 1.8:
            continue
        bed_id = _utc_free_id("bed", len(beds) + 1)
        beds.append(
            {
                "bed_id": bed_id,
                "bbox_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                "polygon": _contour_polygon(contour, 0.006),
                "area_pixels": area,
                "orientation": "vertical" if h >= w else "horizontal",
                "plant_count": 0,
                "missing_gap_count": 0,
                "weak_plant_count": 0,
            }
        )
        cv2.drawContours(bed_mask, [contour], -1, 255, thickness=-1)

    beds.sort(key=lambda row: (row["bbox_xyxy"][0], row["bbox_xyxy"][1]))
    for index, bed in enumerate(beds, start=1):
        bed["bed_id"] = _utc_free_id("bed", index)
    return beds, bed_mask


def _projection_beds(hsv: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    height, width = hsv.shape[:2]
    dark = ((hsv[:, :, 2] < 125) & (hsv[:, :, 1] < 85)).astype(np.uint8)
    beds = _projection_intervals_to_beds(dark, axis="x")
    if not beds:
        beds = _projection_intervals_to_beds(dark, axis="y")
    bed_mask = np.zeros((height, width), dtype=np.uint8)
    for index, bed in enumerate(beds, start=1):
        bed["bed_id"] = _utc_free_id("bed", index)
        x1, y1, x2, y2 = [int(round(value)) for value in bed["bbox_xyxy"]]
        cv2.rectangle(bed_mask, (x1, y1), (x2, y2), 255, -1)
    return beds, bed_mask


def _projection_intervals_to_beds(dark_mask: np.ndarray, axis: str) -> List[Dict[str, Any]]:
    height, width = dark_mask.shape[:2]
    length = width if axis == "x" else height
    score = dark_mask.mean(axis=0 if axis == "x" else 1)
    kernel_size = max(51, min(401, int(length * 0.04)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
    smooth = np.convolve(score, kernel, mode="same")
    threshold = max(0.34, float(smooth.mean() + smooth.std() * 0.35))
    active = smooth > threshold
    intervals: List[Tuple[int, int]] = []
    start = None
    min_span = max(80, int(length * 0.035))
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        if (not value or index == length - 1) and start is not None:
            end = index if not value else index + 1
            if end - start >= min_span:
                intervals.append((start, end))
            start = None
    intervals = _merge_close_intervals(intervals, max(120, int(length * 0.06)))

    beds: List[Dict[str, Any]] = []
    for start, end in intervals:
        if axis == "x":
            bbox = [float(start), 0.0, float(end), float(height)]
            polygon = _bbox_points(*bbox)
            orientation = "vertical"
            area = float((end - start) * height)
        else:
            bbox = [0.0, float(start), float(width), float(end)]
            polygon = _bbox_points(*bbox)
            orientation = "horizontal"
            area = float((end - start) * width)
        beds.append(
            {
                "bed_id": _utc_free_id("bed", len(beds) + 1),
                "bbox_xyxy": bbox,
                "polygon": polygon,
                "area_pixels": area,
                "orientation": orientation,
                "plant_count": 0,
                "missing_gap_count": 0,
                "weak_plant_count": 0,
            }
        )
    return beds


def _merge_close_intervals(intervals: List[Tuple[int, int]], max_gap: int) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= max_gap:
            merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        return np.array([0.0, 1.0], dtype=np.float32)
    return (vector / norm).astype(np.float32)


def _clip_point(point: np.ndarray, image_shape: Tuple[int, int]) -> List[float]:
    height, width = image_shape
    return [
        round(float(np.clip(point[0], 0.0, max(0.0, width - 1.0))), 1),
        round(float(np.clip(point[1], 0.0, max(0.0, height - 1.0))), 1),
    ]


def _line_polygon(start: np.ndarray, end: np.ndarray, thickness: float, image_shape: Tuple[int, int]) -> List[List[float]]:
    axis = _normalize_vector(end - start)
    normal = np.array([-axis[1], axis[0]], dtype=np.float32) * max(3.0, thickness / 2.0)
    return [
        _clip_point(start + normal, image_shape),
        _clip_point(end + normal, image_shape),
        _clip_point(end - normal, image_shape),
        _clip_point(start - normal, image_shape),
    ]


def _bed_axis_model(bed: Dict[str, Any], plants: List[Dict[str, Any]], image_shape: Tuple[int, int]) -> Dict[str, Any]:
    height, width = image_shape
    default_axis = np.array([0.0, 1.0], dtype=np.float32) if bed.get("orientation") == "vertical" else np.array([1.0, 0.0], dtype=np.float32)
    if plants:
        points = np.array([plant["centroid_xy"] for plant in plants], dtype=np.float32)
        center = points.mean(axis=0)
        if len(plants) >= 2:
            centered = points - center
            covariance = np.cov(centered.T)
            _, eigenvectors = np.linalg.eigh(covariance)
            axis = _normalize_vector(eigenvectors[:, -1].astype(np.float32))
        else:
            axis = default_axis
    else:
        left, top, right, bottom = [float(value) for value in bed["bbox_xyxy"]]
        center = np.array([(left + right) / 2.0, (top + bottom) / 2.0], dtype=np.float32)
        axis = default_axis
    if float(np.dot(axis, default_axis)) < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]], dtype=np.float32)

    polygon_points = np.array(bed.get("polygon") or _poly_from_bbox_dict(bed), dtype=np.float32)
    projections = [float(np.dot(point - center, axis)) for point in polygon_points]
    if not projections:
        projections = [0.0]
    start = center + axis * min(projections)
    end = center + axis * max(projections)

    return {
        "center": center,
        "axis": axis,
        "normal": normal,
        "start": start,
        "end": end,
        "bed_min_t": float(min(projections)),
        "bed_max_t": float(max(projections)),
        "centerline_points": [_clip_point(start, (height, width)), _clip_point(end, (height, width))],
        "centerline_polygon": _line_polygon(start, end, 10.0, (height, width)),
    }


def _poly_from_bbox_dict(row: Dict[str, Any]) -> List[List[float]]:
    bbox = row.get("bbox_xyxy", [])
    if not isinstance(bbox, list) or len(bbox) < 4:
        return []
    return _bbox_points(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _section_label(point: Tuple[float, float], orientation: str, image_shape: Tuple[int, int]) -> str:
    height, width = image_shape
    if orientation == "vertical":
        ratio = point[1] / max(1.0, float(height))
        if ratio < 0.34:
            return "northern"
        if ratio < 0.67:
            return "central"
        return "southern"
    ratio = point[0] / max(1.0, float(width))
    if ratio < 0.34:
        return "western"
    if ratio < 0.67:
        return "central"
    return "eastern"


def _project_point(point: List[float], center: np.ndarray, axis: np.ndarray, normal: np.ndarray) -> Tuple[float, float]:
    vector = np.array(point, dtype=np.float32) - center
    return float(np.dot(vector, axis)), float(np.dot(vector, normal))


def _expected_slot_bbox(center_xy: List[float], radius: float) -> List[float]:
    return [
        float(center_xy[0] - radius),
        float(center_xy[1] - radius),
        float(center_xy[0] + radius),
        float(center_xy[1] + radius),
    ]


def _slot_patch_stats(center_xy: List[float], radius: float, green_mask: np.ndarray, gray_image: np.ndarray) -> Dict[str, float | bool]:
    height, width = green_mask.shape[:2]
    x1 = max(0, int(np.floor(center_xy[0] - radius)))
    y1 = max(0, int(np.floor(center_xy[1] - radius)))
    x2 = min(width, int(np.ceil(center_xy[0] + radius)))
    y2 = min(height, int(np.ceil(center_xy[1] + radius)))
    patch_area = float(max(1, (x2 - x1) * (y2 - y1)))
    green_patch = green_mask[y1:y2, x1:x2]
    gray_patch = gray_image[y1:y2, x1:x2]
    green_ratio = float(np.count_nonzero(green_patch)) / patch_area if green_patch.size else 0.0
    dark_ratio = float(np.count_nonzero(gray_patch < 72)) / patch_area if gray_patch.size else 0.0
    edge_clipped = bool(x1 == 0 or y1 == 0 or x2 >= width or y2 >= height)
    return {
        "slot_green_ratio": round(float(green_ratio), 3),
        "slot_dark_ratio": round(float(dark_ratio), 3),
        "edge_clipped": edge_clipped,
    }


def _score_plant_features(
    plant: Dict[str, Any],
    green_mask: np.ndarray,
    gray_image: np.ndarray,
    local_area_median: float,
    local_spacing: float,
    median_spacing: float,
) -> Dict[str, float]:
    height, width = green_mask.shape[:2]
    x1, y1, x2, y2 = [int(round(value)) for value in plant["bbox_xyxy"]]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    patch_green = green_mask[y1:y2, x1:x2]
    patch_gray = gray_image[y1:y2, x1:x2]
    patch_area = float(max(1, (x2 - x1) * (y2 - y1)))
    green_ratio = float(np.count_nonzero(patch_green)) / patch_area
    texture_strength = float(cv2.Laplacian(patch_gray, cv2.CV_32F).var()) if patch_gray.size else 0.0
    canopy_density = float(plant.get("canopy_area_pixels", 0.0)) / patch_area
    occupancy_footprint = float(plant.get("occupancy_footprint", canopy_density))
    canopy_compactness = float(plant.get("canopy_compactness", 0.0))
    canopy_fragmentation = float(plant.get("canopy_fragmentation", 0.0))
    local_area_median = max(1.0, local_area_median)
    local_spacing = max(1.0, local_spacing)
    median_spacing = max(1.0, median_spacing)
    neighborhood_consistency = max(0.0, 1.0 - abs(float(plant.get("canopy_area_pixels", 0.0)) - local_area_median) / local_area_median)
    spacing_consistency = max(0.0, 1.0 - abs(local_spacing - median_spacing) / median_spacing)
    rgb_confidence = min(1.0, max(0.0, green_ratio * 1.6))
    texture_density = min(1.0, texture_strength / 420.0)
    crown_confidence = (
        min(1.0, canopy_density * 1.35) * 0.18
        + min(1.0, occupancy_footprint * 1.25) * 0.16
        + max(0.0, min(1.0, canopy_compactness)) * 0.12
        + rgb_confidence * 0.2
        + texture_density * 0.12
        + neighborhood_consistency * 0.11
        + spacing_consistency * 0.11
        + max(0.0, 1.0 - canopy_fragmentation) * 0.1
    )
    return {
        "canopy_density": round(canopy_density, 3),
        "occupancy_footprint": round(occupancy_footprint, 3),
        "canopy_compactness": round(canopy_compactness, 3),
        "canopy_fragmentation": round(canopy_fragmentation, 3),
        "texture_strength": round(texture_strength, 1),
        "texture_density": round(texture_density, 3),
        "rgb_vegetation_confidence": round(rgb_confidence, 3),
        "local_neighborhood_consistency": round(neighborhood_consistency, 3),
        "spacing_consistency": round(spacing_consistency, 3),
        "crown_confidence": round(float(np.clip(crown_confidence, 0.0, 1.0)), 3),
    }


def _assign_bed_id(point: Tuple[float, float], beds: List[Dict[str, Any]], bed_mask: np.ndarray) -> str:
    x, y = int(round(point[0])), int(round(point[1]))
    if 0 <= y < bed_mask.shape[0] and 0 <= x < bed_mask.shape[1] and bed_mask[y, x] > 0:
        for bed in beds:
            left, top, right, bottom = bed["bbox_xyxy"]
            if left <= point[0] <= right and top <= point[1] <= bottom:
                return str(bed["bed_id"])
    return ""


def _detect_plants(green_mask: np.ndarray, brown_mask: np.ndarray, beds: List[Dict[str, Any]], bed_mask: np.ndarray, image: np.ndarray) -> List[Dict[str, Any]]:
    height, width = green_mask.shape[:2]
    bed_green = cv2.bitwise_and(green_mask, cv2.dilate(bed_mask, np.ones((21, 21), np.uint8)))
    contours, _ = cv2.findContours(bed_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(120.0, width * height * 0.00008)
    plants: List[Dict[str, Any]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 5:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
        bed_id = _assign_bed_id((cx, cy), beds, bed_mask)
        if not bed_id:
            continue
        bbox_area = float(max(1, w * h))
        local_mask = np.zeros((h, w), dtype=np.uint8)
        shifted_contour = contour.copy()
        shifted_contour[:, :, 0] -= x
        shifted_contour[:, :, 1] -= y
        cv2.drawContours(local_mask, [shifted_contour], -1, 255, -1)
        patch_brown = brown_mask[y: min(height, y + h), x: min(width, x + w)]
        brown_pixels = int(np.count_nonzero(cv2.bitwise_and(patch_brown, local_mask)))
        brown_ratio = brown_pixels / max(1.0, area)
        hull_area = float(cv2.contourArea(cv2.convexHull(contour))) if len(contour) >= 3 else area
        perimeter = float(cv2.arcLength(contour, True))
        solidity = area / max(1.0, hull_area)
        circularity = (4.0 * np.pi * area) / max(1.0, perimeter * perimeter)
        canopy_compactness = float(np.clip(solidity * 0.65 + circularity * 0.35, 0.0, 1.0))
        canopy_fragmentation = float(np.clip((1.0 - solidity) * 0.65 + max(0.0, 1.0 - circularity) * 0.35, 0.0, 1.0))
        edge_clipped = bool(x <= 2 or y <= 2 or (x + w) >= width - 2 or (y + h) >= height - 2)
        plants.append(
            {
                "plant_id": _utc_free_id("plant", len(plants) + 1),
                "bed_id": bed_id,
                "centroid_xy": [round(cx, 1), round(cy, 1)],
                "bbox_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                "bbox_area_pixels": round(bbox_area, 1),
                "canopy_area_pixels": area,
                "canopy_diameter_pixels": round(float((4.0 * area / np.pi) ** 0.5), 1),
                "occupancy_footprint": round(area / bbox_area, 3),
                "canopy_compactness": round(canopy_compactness, 3),
                "canopy_fragmentation": round(canopy_fragmentation, 3),
                "brown_ratio": round(float(brown_ratio), 3),
                "edge_clipped": edge_clipped,
                "weak_flag": False,
                "brown_dead_flag": False,
                "row_id": "",
            }
        )

    by_bed: Dict[str, List[Dict[str, Any]]] = {}
    for plant in plants:
        by_bed.setdefault(str(plant["bed_id"]), []).append(plant)
    for bed in beds:
        rows = by_bed.get(str(bed["bed_id"]), [])
        areas = [float(row["canopy_area_pixels"]) for row in rows]
        median_area = float(np.median(areas)) if areas else 0.0
        for row in rows:
            row["bed_median_canopy_area_pixels"] = round(median_area, 1)
        bed["plant_count"] = len(rows)
        bed["weak_plant_count"] = 0
    return plants


def _build_row_models(
    plants: List[Dict[str, Any]],
    beds: List[Dict[str, Any]],
    green_mask: np.ndarray,
    image: np.ndarray,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    image_shape = green_mask.shape[:2]
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    by_bed: Dict[str, List[Dict[str, Any]]] = {}
    for plant in plants:
        by_bed.setdefault(str(plant["bed_id"]), []).append(plant)

    rows: List[Dict[str, Any]] = []
    expected_positions: List[Dict[str, Any]] = []
    sparse_zones: List[Dict[str, Any]] = []
    next_row_number = 1

    for bed in beds:
        bed_id = str(bed["bed_id"])
        bed_plants = by_bed.get(bed_id, [])
        if not bed_plants:
            continue

        axis_model = _bed_axis_model(bed, bed_plants, image_shape)
        center = axis_model["center"]
        axis = axis_model["axis"]
        normal = axis_model["normal"]
        median_diameter = float(np.median([row["canopy_diameter_pixels"] for row in bed_plants])) if bed_plants else 18.0

        for plant in bed_plants:
            projection, cross_offset = _project_point(plant["centroid_xy"], center, axis, normal)
            plant["_row_projection"] = projection
            plant["_row_cross_offset"] = cross_offset

        lane_groups: List[List[Dict[str, Any]]] = [bed_plants]

        bed_row_ids: List[str] = []
        bed_expected_count = 0
        bed_sparse_count = 0
        bed_occupancy_scores: List[float] = []
        bed_consistency_scores: List[float] = []
        bed_confidence_scores: List[float] = []
        bed_summaries: List[str] = []

        for lane_plants in lane_groups:
            lane_plants = sorted(lane_plants, key=lambda row: float(row["_row_projection"]))
            actual_projections = [float(row["_row_projection"]) for row in lane_plants]
            actual_distances = [actual_projections[index + 1] - actual_projections[index] for index in range(len(actual_projections) - 1)]
            positive_distances = [distance for distance in actual_distances if distance > 0]
            if positive_distances:
                cadence_distances = sorted(positive_distances)[: max(2, int(np.ceil(len(positive_distances) * 0.65)))]
                median_spacing = float(np.median(cadence_distances))
            else:
                median_spacing = max(24.0, median_diameter * 2.1)
            median_spacing = max(median_spacing, median_diameter * 1.20, 16.0)
            lane_cross_center = float(np.mean([float(plant["_row_cross_offset"]) for plant in lane_plants]))
            lane_center = center + normal * lane_cross_center
            lane_row_id = _utc_free_id("row", next_row_number)
            next_row_number += 1
            lane_start = lane_center + axis * min(actual_projections)
            lane_end = lane_center + axis * max(actual_projections)
            lane_centerline_points = [_clip_point(lane_start, image_shape), _clip_point(lane_end, image_shape)]
            lane_centerline_polygon = _line_polygon(lane_start, lane_end, 8.0, image_shape)

            bed_min_t = float(min(actual_projections)) if actual_projections else float(axis_model["bed_min_t"])
            bed_max_t = float(max(actual_projections)) if actual_projections else float(axis_model["bed_max_t"])

            def slot_series(offset: float) -> List[float]:
                k_min = int(np.floor((bed_min_t - offset) / median_spacing)) - 1
                k_max = int(np.ceil((bed_max_t - offset) / median_spacing)) + 1
                return [
                    float(offset + index * median_spacing)
                    for index in range(k_min, k_max + 1)
                    if bed_min_t - median_spacing * 0.28 <= float(offset + index * median_spacing) <= bed_max_t + median_spacing * 0.28
                ]

            def slot_match_score(candidate_positions: List[float]) -> float:
                used = [False] * len(actual_projections)
                matches = 0
                for position in candidate_positions:
                    best_index = None
                    best_distance = median_spacing * 0.52
                    for index, projection in enumerate(actual_projections):
                        if used[index]:
                            continue
                        distance = abs(projection - position)
                        if distance <= best_distance:
                            best_distance = distance
                            best_index = index
                    if best_index is not None:
                        used[best_index] = True
                        matches += 1
                return matches - abs(len(candidate_positions) - len(actual_projections)) * 0.35

            slot_positions = actual_projections[:]
            if actual_projections:
                base_projection = actual_projections[0]
                candidate_offsets = [float(base_projection - median_spacing * fraction) for fraction in np.linspace(0.0, 1.0, 17)]
                best_positions = slot_positions
                best_score = -1e9
                for offset in candidate_offsets:
                    candidate_positions = slot_series(offset)
                    score = slot_match_score(candidate_positions)
                    if score > best_score:
                        best_score = score
                        best_positions = candidate_positions
                slot_positions = best_positions if best_positions else actual_projections[:]

            local_areas = [float(row["canopy_area_pixels"]) for row in lane_plants]
            area_median = float(np.median(local_areas)) if local_areas else 0.0
            for index, plant in enumerate(lane_plants):
                neighborhood = lane_plants[max(0, index - 2): min(len(lane_plants), index + 3)]
                local_area_median = float(np.median([float(row["canopy_area_pixels"]) for row in neighborhood])) if neighborhood else area_median
                neighbor_distances = []
                if index > 0:
                    neighbor_distances.append(actual_projections[index] - actual_projections[index - 1])
                if index < len(lane_plants) - 1:
                    neighbor_distances.append(actual_projections[index + 1] - actual_projections[index])
                local_spacing = float(np.median([distance for distance in neighbor_distances if distance > 0])) if neighbor_distances else median_spacing
                feature_scores = _score_plant_features(plant, green_mask, gray_image, local_area_median, local_spacing, median_spacing)
                plant.update(feature_scores)
                plant["row_id"] = lane_row_id

            row_area_baseline = float(np.median([float(row.get("canopy_area_pixels", 0.0)) for row in lane_plants])) if lane_plants else 0.0
            row_density_baseline = float(np.median([float(row.get("canopy_density", 0.0)) for row in lane_plants])) if lane_plants else 0.0
            row_occupancy_baseline = float(np.median([float(row.get("occupancy_footprint", 0.0)) for row in lane_plants])) if lane_plants else 0.0
            row_compactness_baseline = float(np.median([float(row.get("canopy_compactness", 0.0)) for row in lane_plants])) if lane_plants else 0.0
            row_rgb_baseline = float(np.median([float(row.get("rgb_vegetation_confidence", 0.0)) for row in lane_plants])) if lane_plants else 0.0

            for index, plant in enumerate(lane_plants):
                neighbors = [row for row in lane_plants[max(0, index - 2): min(len(lane_plants), index + 3)] if row is not plant]
                if not neighbors:
                    neighbors = [row for row in lane_plants if row is not plant]
                neighbor_count = len(neighbors)

                local_area_baseline = float(np.median([float(row.get("canopy_area_pixels", 0.0)) for row in neighbors])) if neighbors else row_area_baseline
                local_density_baseline = float(np.median([float(row.get("canopy_density", 0.0)) for row in neighbors])) if neighbors else row_density_baseline
                local_occupancy_baseline = float(np.median([float(row.get("occupancy_footprint", 0.0)) for row in neighbors])) if neighbors else row_occupancy_baseline
                local_compactness_baseline = float(np.median([float(row.get("canopy_compactness", 0.0)) for row in neighbors])) if neighbors else row_compactness_baseline
                local_rgb_baseline = float(np.median([float(row.get("rgb_vegetation_confidence", 0.0)) for row in neighbors])) if neighbors else row_rgb_baseline
                neighbor_health = float(np.mean([float(row.get("crown_confidence", 0.0)) for row in neighbors])) if neighbors else float(plant.get("crown_confidence", 0.0))

                area_ratio = float(plant.get("canopy_area_pixels", 0.0)) / max(1.0, local_area_baseline)
                density_ratio = float(plant.get("canopy_density", 0.0)) / max(0.05, local_density_baseline)
                occupancy_ratio = float(plant.get("occupancy_footprint", 0.0)) / max(0.05, local_occupancy_baseline)
                compactness_ratio = float(plant.get("canopy_compactness", 0.0)) / max(0.05, local_compactness_baseline)
                rgb_ratio = float(plant.get("rgb_vegetation_confidence", 0.0)) / max(0.05, local_rgb_baseline)
                fragmentation = float(plant.get("canopy_fragmentation", 0.0))
                edge_penalty = 0.12 if plant.get("edge_clipped") else 0.0
                neighbor_penalty = 0.08 if neighbor_count < 2 else 0.0
                neighbor_contrast = max(0.0, neighbor_health - float(plant.get("crown_confidence", 0.0)))

                area_score = float(np.clip(area_ratio / 1.08, 0.0, 1.0))
                density_score = float(np.clip(density_ratio / 1.06, 0.0, 1.0))
                occupancy_score = float(np.clip(occupancy_ratio / 1.06, 0.0, 1.0))
                compactness_score = float(np.clip(compactness_ratio / 1.04, 0.0, 1.0))
                rgb_score = float(np.clip(rgb_ratio / 1.05, 0.0, 1.0))
                relative_vigor_score = float(
                    np.clip(
                        area_score * 0.22
                        + occupancy_score * 0.14
                        + compactness_score * 0.1
                        + density_score * 0.12
                        + rgb_score * 0.12
                        + float(plant.get("texture_density", 0.0)) * 0.06
                        + float(plant.get("spacing_consistency", 0.0)) * 0.08
                        + float(plant.get("local_neighborhood_consistency", 0.0)) * 0.08
                        + max(0.0, 1.0 - fragmentation) * 0.08,
                        0.0,
                        1.0,
                    )
                )

                weakness_confidence = float(
                    np.clip(
                        np.clip((0.84 - area_ratio) / 0.34, 0.0, 1.0) * 0.26
                        + np.clip((0.88 - occupancy_ratio) / 0.34, 0.0, 1.0) * 0.16
                        + np.clip((0.88 - density_ratio) / 0.3, 0.0, 1.0) * 0.12
                        + np.clip((0.9 - compactness_ratio) / 0.28, 0.0, 1.0) * 0.1
                        + np.clip((fragmentation - 0.14) / 0.4, 0.0, 1.0) * 0.14
                        + np.clip((0.7 - float(plant.get("spacing_consistency", 0.0))) / 0.28, 0.0, 1.0) * 0.05
                        + np.clip((0.68 - float(plant.get("local_neighborhood_consistency", 0.0))) / 0.28, 0.0, 1.0) * 0.07
                        + np.clip(neighbor_contrast / 0.3, 0.0, 1.0) * 0.1
                        - edge_penalty
                        - neighbor_penalty,
                        0.0,
                        1.0,
                    )
                )
                brown_ratio = float(plant.get("brown_ratio", 0.0))
                brown_dead_confidence = float(
                    np.clip(
                        np.clip((brown_ratio - 0.12) / 0.24, 0.0, 1.0) * 0.34
                        + np.clip((0.9 - relative_vigor_score) / 0.45, 0.0, 1.0) * 0.16
                        + np.clip((0.78 - float(plant.get("rgb_vegetation_confidence", 0.0))) / 0.42, 0.0, 1.0) * 0.12
                        + np.clip((0.84 - occupancy_ratio) / 0.32, 0.0, 1.0) * 0.14
                        + np.clip((fragmentation - 0.18) / 0.34, 0.0, 1.0) * 0.12
                        + np.clip((0.82 - float(plant.get("canopy_compactness", 0.0))) / 0.32, 0.0, 1.0) * 0.06
                        + np.clip((0.94 - area_ratio) / 0.28, 0.0, 1.0) * 0.06
                        + np.clip(neighbor_contrast / 0.28, 0.0, 1.0) * 0.06
                        - edge_penalty
                        - (0.1 if neighbor_count == 0 else 0.0),
                        0.0,
                        1.0,
                    )
                )

                brown_dead_flag = bool(
                    neighbor_count >= 1
                    and brown_dead_confidence >= 0.6
                    and (brown_ratio >= 0.15 or fragmentation >= 0.45)
                    and (area_ratio < 0.95 or relative_vigor_score < 0.72)
                )
                weak_flag = bool(
                    not brown_dead_flag
                    and weakness_confidence >= 0.56
                    and float(plant.get("rgb_vegetation_confidence", 0.0)) >= 0.2
                    and float(plant.get("canopy_density", 0.0)) >= 0.16
                    and area_ratio < 0.96
                )

                plant.update(
                    {
                        "row_relative_area_ratio": round(area_ratio, 3),
                        "row_relative_density_ratio": round(density_ratio, 3),
                        "row_relative_occupancy_ratio": round(occupancy_ratio, 3),
                        "row_relative_compactness_ratio": round(compactness_ratio, 3),
                        "local_row_average_deviation": round(area_ratio - 1.0, 3),
                        "local_vigor_baseline": round(neighbor_health, 3),
                        "relative_vigor_score": round(relative_vigor_score, 3),
                        "neighbor_health_baseline": round(neighbor_health, 3),
                        "weakness_confidence": round(weakness_confidence, 3),
                        "brown_dead_confidence": round(brown_dead_confidence, 3),
                        "weak_flag": weak_flag,
                        "brown_dead_flag": brown_dead_flag,
                        "weak_reason": "Row-relative crown vigor is significantly below neighboring crowns in the same planting structure.",
                        "brown_dead_reason": "Crown shows low green occupancy, elevated brown transition, and structural decline relative to neighboring crowns.",
                    }
                )

            lane_plant_by_id = {str(plant["plant_id"]): plant for plant in lane_plants}
            unmatched = {str(plant["plant_id"]) for plant in lane_plants}
            slot_entries: List[Dict[str, Any]] = []
            lane_cross_offsets = [abs(float(plant["_row_cross_offset"]) - lane_cross_center) for plant in lane_plants]
            cross_limit = max(20.0, float(np.percentile(lane_cross_offsets, 80)) + median_diameter * 0.2) if lane_cross_offsets else max(16.0, median_diameter * 0.95)
            slot_radius = max(9.0, min(24.0, median_spacing * 0.14))

            for slot_index, projection in enumerate(slot_positions, start=1):
                slot_center = lane_center + axis * projection
                slot_center_xy = _clip_point(slot_center, image_shape)
                best_match: Dict[str, Any] | None = None
                best_score = 1e9
                for plant in lane_plants:
                    plant_id = str(plant["plant_id"])
                    if plant_id not in unmatched:
                        continue
                    delta_projection = abs(float(plant["_row_projection"]) - projection)
                    delta_cross = abs(float(plant["_row_cross_offset"]) - lane_cross_center)
                    if delta_projection > median_spacing * 0.62 or delta_cross > cross_limit:
                        continue
                    score = delta_projection + delta_cross * 0.45
                    if score < best_score:
                        best_score = score
                        best_match = plant

                slot_status = "missing"
                if best_match is not None:
                    slot_status = "weak" if best_match.get("weak_flag") or best_match.get("brown_dead_flag") else "occupied"
                    unmatched.discard(str(best_match["plant_id"]))
                slot_entries.append(
                    {
                        "slot_id": _utc_free_id("slot", len(expected_positions) + len(slot_entries) + 1),
                        "row_id": lane_row_id,
                        "bed_id": bed_id,
                        "slot_index": slot_index,
                        "status": slot_status,
                        "center_xy": slot_center_xy,
                        "bbox_xyxy": _expected_slot_bbox(slot_center_xy, slot_radius),
                        "expected_spacing_pixels": round(median_spacing, 1),
                        "matched_plant_id": best_match.get("plant_id") if best_match else "",
                        "confidence": round(
                            float(
                                max(
                                    float(best_match.get("crown_confidence", 0.0) or 0.0),
                                    float(best_match.get("weakness_confidence", 0.0) or 0.0),
                                    float(best_match.get("brown_dead_confidence", 0.0) or 0.0),
                                )
                            )
                            if best_match
                            else max(0.28, 1.0 - slot_index / max(3.0, len(slot_positions) * 1.5)),
                            3,
                        ),
                        "location_description": f"{_section_label((slot_center_xy[0], slot_center_xy[1]), str(bed.get('orientation', 'vertical')), image_shape)} section of {bed_id}",
                        "gap_candidate": False,
                        "gap_confidence": 0.0,
                        "neighbor_support_count": 0,
                        "left_neighbor_confirmed": False,
                        "right_neighbor_confirmed": False,
                    }
                )

            occupied_slots = sum(1 for slot in slot_entries if slot["status"] != "missing")
            weak_slots = sum(1 for slot in slot_entries if slot["status"] == "weak")
            missing_slots = sum(1 for slot in slot_entries if slot["status"] == "missing")
            occupancy_density = occupied_slots / max(1, len(slot_entries))
            consistency_values = [float(plant.get("local_neighborhood_consistency", 0.0)) for plant in lane_plants]
            spacing_values = [float(plant.get("spacing_consistency", 0.0)) for plant in lane_plants]
            cross_spread = float(np.percentile(lane_cross_offsets, 80)) if lane_cross_offsets else cross_limit
            row_alignment_score = float(np.clip(1.0 - cross_spread / max(cross_limit * 1.35, median_diameter), 0.0, 1.0))
            spacing_cv = float(np.std(positive_distances) / max(median_spacing, 1.0)) if len(positive_distances) >= 2 else 0.45
            row_spacing_confidence = float(np.clip(1.0 - spacing_cv / 0.62, 0.0, 1.0))
            row_continuity_score = float(np.clip(occupancy_density * 0.72 + max(0.0, 1.0 - missing_slots / max(1, len(slot_entries))) * 0.28, 0.0, 1.0))
            row_consistency = (
                occupancy_density * 0.45
                + (float(np.mean(consistency_values)) if consistency_values else 0.0) * 0.30
                + (float(np.mean(spacing_values)) if spacing_values else 0.0) * 0.25
            )
            row_consistency_clamped = float(np.clip(row_consistency, 0.0, 1.0))
            row_confidence = float(
                np.clip(
                    row_alignment_score * 0.28
                    + row_spacing_confidence * 0.24
                    + row_continuity_score * 0.26
                    + row_consistency_clamped * 0.22,
                    0.0,
                    1.0,
                )
            )
            lane_vigor_baseline = float(np.median([float(plant.get("relative_vigor_score", 0.0)) for plant in lane_plants])) if lane_plants else 0.0

            for slot_index, slot in enumerate(slot_entries):
                stats = _slot_patch_stats(slot["center_xy"], slot_radius, green_mask, gray_image)
                green_ratio = float(stats["slot_green_ratio"])
                dark_ratio = float(stats["slot_dark_ratio"])
                edge_clipped = bool(stats["edge_clipped"])
                left_confirmed = slot_index > 0 and slot_entries[slot_index - 1]["status"] in {"occupied", "weak"}
                right_confirmed = slot_index < len(slot_entries) - 1 and slot_entries[slot_index + 1]["status"] in {"occupied", "weak"}
                neighbor_support = int(left_confirmed) + int(right_confirmed)
                interior_slot = 0 < slot_index < len(slot_entries) - 1

                slot.update(
                    {
                        "slot_green_ratio": green_ratio,
                        "slot_dark_ratio": dark_ratio,
                        "edge_clipped": edge_clipped,
                        "left_neighbor_confirmed": left_confirmed,
                        "right_neighbor_confirmed": right_confirmed,
                        "neighbor_support_count": neighbor_support,
                        "row_spacing_uncertainty": round(1.0 - row_consistency_clamped, 3),
                        "row_confidence": round(row_confidence, 3),
                    }
                )
                if slot["status"] != "missing":
                    matched_plant = lane_plant_by_id.get(str(slot.get("matched_plant_id", "")))
                    if matched_plant:
                        occupancy_class = "brown_dead_crown" if matched_plant.get("brown_dead_flag") else "weak_crown" if matched_plant.get("weak_flag") else "healthy_crown"
                        slot.update(
                            {
                                "occupancy_class": occupancy_class,
                                "occupancy_score": round(float(matched_plant.get("relative_vigor_score", matched_plant.get("crown_confidence", 0.0)) or 0.0), 3),
                                "local_vigor_baseline": round(float(matched_plant.get("local_vigor_baseline", 0.0) or 0.0), 3),
                                "neighbor_comparison": (
                                    f"relative vigor {float(matched_plant.get('relative_vigor_score', 0.0) or 0.0):.2f} "
                                    f"vs row-neighbor baseline {float(matched_plant.get('local_vigor_baseline', 0.0) or 0.0):.2f}"
                                ),
                                "reason": "Occupied expected crown position validated against the inferred row rhythm.",
                            }
                        )
                    continue

                base_confidence = 0.34 + row_consistency_clamped * 0.26
                if neighbor_support == 2:
                    base_confidence += 0.28
                elif neighbor_support == 1:
                    base_confidence += 0.08
                else:
                    base_confidence -= 0.08

                base_confidence -= min(0.34, green_ratio * 2.6)
                base_confidence -= min(0.14, dark_ratio * 0.18)
                if edge_clipped:
                    base_confidence -= 0.16
                if green_ratio > 0.045:
                    base_confidence -= 0.10
                if dark_ratio > 0.74:
                    base_confidence -= 0.08

                gap_candidate = False
                if interior_slot:
                    gap_candidate = neighbor_support == 2 and green_ratio <= 0.085 and row_consistency_clamped >= 0.46
                else:
                    gap_candidate = neighbor_support >= 1 and not edge_clipped and green_ratio <= 0.025 and row_consistency_clamped >= 0.82

                gap_confidence = float(np.clip(base_confidence, 0.0, 0.98))
                slot["gap_candidate"] = bool(gap_candidate and gap_confidence >= 0.42)
                slot["gap_confidence"] = round(gap_confidence, 3)
                slot["occupancy_class"] = "true_missing_position" if slot["gap_candidate"] else "empty_unconfirmed"
                slot["occupancy_score"] = round(float(np.clip(1.0 - green_ratio * 4.0 - dark_ratio * 0.08, 0.0, 1.0)), 3)
                slot["local_vigor_baseline"] = round(lane_vigor_baseline, 3)
                slot["neighbor_comparison"] = f"{neighbor_support}/2 neighboring expected positions support this missing-slot interpretation"
                slot["gap_reason"] = (
                    "Expected planting position is empty and neighboring crowns confirm the row spacing pattern."
                    if slot["gap_candidate"]
                    else "Expected planting position lacks enough confirmed row support to be treated as a missing plant."
                )

            lane_sparse_zones: List[Dict[str, Any]] = []
            segment_count = max(3, min(6, int(round(len(slot_entries) / 4.0)))) if slot_entries else 0
            if segment_count:
                segment_size = max(1, int(np.ceil(len(slot_entries) / segment_count)))
                for segment_index in range(segment_count):
                    segment_slots = slot_entries[segment_index * segment_size:(segment_index + 1) * segment_size]
                    if not segment_slots:
                        continue
                    occupied = sum(1 for slot in segment_slots if slot["status"] == "occupied")
                    weak = sum(1 for slot in segment_slots if slot["status"] == "weak")
                    missing = sum(1 for slot in segment_slots if slot["status"] == "missing")
                    occupancy_ratio = occupied / max(1, len(segment_slots))
                    weak_ratio = weak / max(1, len(segment_slots))
                    if occupancy_ratio >= 0.7 and weak_ratio <= 0.35 and missing <= 1:
                        continue
                    centers = np.array([slot["center_xy"] for slot in segment_slots], dtype=np.float32)
                    center_xy = centers.mean(axis=0)
                    cross_padding = max(18.0, median_diameter * 1.05)
                    along_padding = max(20.0, median_spacing * 0.48)
                    segment_start = np.array(segment_slots[0]["center_xy"], dtype=np.float32)
                    segment_end = np.array(segment_slots[-1]["center_xy"], dtype=np.float32)
                    left = float(min(slot["bbox_xyxy"][0] for slot in segment_slots) - cross_padding)
                    top = float(min(slot["bbox_xyxy"][1] for slot in segment_slots) - along_padding)
                    right = float(max(slot["bbox_xyxy"][2] for slot in segment_slots) + cross_padding)
                    bottom = float(max(slot["bbox_xyxy"][3] for slot in segment_slots) + along_padding)
                    evidence_density = float((weak + missing) / max(1, len(segment_slots)))
                    zone = {
                        "sparse_zone_id": _utc_free_id("sparse", len(sparse_zones) + len(lane_sparse_zones) + 1),
                        "row_id": lane_row_id,
                        "bed_id": bed_id,
                        "bbox_xyxy": [left, top, right, bottom],
                        "polygon": _line_polygon(segment_start, segment_end, cross_padding * 2.0, image_shape),
                        "occupancy_ratio": round(float(occupancy_ratio), 3),
                        "weak_ratio": round(float(weak_ratio), 3),
                        "evidence_density": round(evidence_density, 3),
                        "confidence": round(float(np.clip(row_confidence * 0.55 + evidence_density * 0.45, 0.0, 1.0)), 3),
                        "row_confidence": round(row_confidence, 3),
                        "missing_slot_count": missing,
                        "priority": "HIGH" if occupancy_ratio < 0.52 or missing >= 2 else "MEDIUM",
                        "location_description": f"{_section_label((float(center_xy[0]), float(center_xy[1])), str(bed.get('orientation', 'vertical')), image_shape)} section of {bed_id}",
                        "reason": "Sparse canopy occupancy relative to expected crown spacing.",
                    }
                    lane_sparse_zones.append(zone)
            sparse_zones.extend(lane_sparse_zones)
            if lane_sparse_zones:
                first_zone = lane_sparse_zones[0]
                row_summary = (
                    f"{lane_row_id} shows inconsistent crown occupancy with sparse regions in the "
                    f"{first_zone['location_description'].split(' section')[0]} section."
                )
            elif weak_slots:
                row_summary = f"{lane_row_id} remains occupied but includes weaker/smaller crowns relative to neighboring plants."
            else:
                row_summary = f"{lane_row_id} shows consistent crown occupancy along the planted strawberry row."

            rows.append(
                {
                    "row_id": lane_row_id,
                    "bed_id": bed_id,
                    "orientation": bed.get("orientation", "vertical"),
                    "centerline_points": lane_centerline_points,
                    "centerline_polygon": lane_centerline_polygon,
                    "estimated_spacing_pixels": round(median_spacing, 1),
                    "observed_crown_count": len(lane_plants),
                    "expected_crown_count": len(slot_entries),
                    "missing_slot_count": missing_slots,
                    "confirmed_gap_count": sum(1 for slot in slot_entries if slot.get("gap_candidate")),
                    "weak_slot_count": weak_slots,
                    "occupancy_density": round(float(occupancy_density), 3),
                    "row_consistency_score": round(row_consistency_clamped, 3),
                    "row_confidence": round(row_confidence, 3),
                    "row_alignment_score": round(row_alignment_score, 3),
                    "row_spacing_confidence": round(row_spacing_confidence, 3),
                    "row_continuity_score": round(row_continuity_score, 3),
                    "row_vigor_baseline": round(lane_vigor_baseline, 3),
                    "summary": row_summary,
                    "sparse_zone_count": len(lane_sparse_zones),
                    "weak_cluster_count": 0,
                    "temporal_signature": {
                        "row_key": f"{bed_id}:{lane_row_id}",
                        "expected_crown_count": len(slot_entries),
                        "observed_crown_count": len(lane_plants),
                        "occupancy_density": round(float(occupancy_density), 3),
                        "row_vigor_baseline": round(lane_vigor_baseline, 3),
                        "confirmed_gap_count": sum(1 for slot in slot_entries if slot.get("gap_candidate")),
                        "weak_slot_count": weak_slots,
                    },
                    "location_description": f"{_section_label(tuple(lane_center), str(bed.get('orientation', 'vertical')), image_shape)} {bed_id}",
                }
            )
            expected_positions.extend(slot_entries)
            bed_row_ids.append(lane_row_id)
            bed_expected_count += len(slot_entries)
            bed_sparse_count += len(lane_sparse_zones)
            bed_occupancy_scores.append(float(occupancy_density))
            bed_consistency_scores.append(row_consistency_clamped)
            bed_confidence_scores.append(row_confidence)
            bed_summaries.append(row_summary)

        bed.update(
            {
                "row_id": bed_row_ids[0] if bed_row_ids else "",
                "row_ids": bed_row_ids,
                "centerline_points": axis_model["centerline_points"],
                "centerline_polygon": axis_model["centerline_polygon"],
                "estimated_spacing_pixels": round(float(np.mean([row.get("estimated_spacing_pixels", 0.0) for row in rows if row.get("bed_id") == bed_id])) if bed_row_ids else 0.0, 1),
                "expected_crown_count": bed_expected_count,
                "occupancy_density": round(float(np.mean(bed_occupancy_scores)) if bed_occupancy_scores else 0.0, 3),
                "row_consistency_score": round(float(np.mean(bed_consistency_scores)) if bed_consistency_scores else 0.0, 3),
                "row_confidence": round(float(np.mean(bed_confidence_scores)) if bed_confidence_scores else 0.0, 3),
                "ai_confidence": round(float(np.mean(bed_confidence_scores)) if bed_confidence_scores else float(bed.get("ai_confidence", 0.0) or 0.0), 3),
                "sparse_zone_count": bed_sparse_count,
                "weak_plant_count": sum(1 for plant in bed_plants if plant.get("weak_flag")),
                "brown_dead_count": sum(1 for plant in bed_plants if plant.get("brown_dead_flag")),
                "bed_occupancy_reasoning": " ".join(bed_summaries[:2]),
            }
        )

    return rows, expected_positions, sparse_zones


def _detect_weak_clusters(
    plants: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    image_shape: Tuple[int, int],
) -> List[Dict[str, Any]]:
    row_lookup = {str(row.get("row_id", "")): row for row in rows}
    by_row: Dict[str, List[Dict[str, Any]]] = {}
    for plant in plants:
        row_id = str(plant.get("row_id", ""))
        if not row_id:
            continue
        by_row.setdefault(row_id, []).append(plant)

    weak_clusters: List[Dict[str, Any]] = []
    for row in rows:
        row_id = str(row.get("row_id", ""))
        lane_plants = sorted(by_row.get(row_id, []), key=lambda plant: float(plant.get("_row_projection", 0.0)))
        if not lane_plants:
            continue
        spacing = max(16.0, float(row.get("estimated_spacing_pixels", 24.0) or 24.0))
        structural = [plant for plant in lane_plants if plant.get("weak_flag") or plant.get("brown_dead_flag")]
        if not structural:
            continue

        groups: List[List[Dict[str, Any]]] = []
        current = [structural[0]]
        for plant in structural[1:]:
            prev = current[-1]
            projection_gap = abs(float(plant.get("_row_projection", 0.0)) - float(prev.get("_row_projection", 0.0)))
            if projection_gap <= spacing * 1.55:
                current.append(plant)
            else:
                groups.append(current)
                current = [plant]
        groups.append(current)

        row_cluster_count = 0
        for group in groups:
            if len(group) < 2 and not any(float(plant.get("brown_dead_confidence", 0.0)) >= 0.75 for plant in group):
                continue
            centers = np.array([plant["centroid_xy"] for plant in group], dtype=np.float32)
            center_xy = centers.mean(axis=0)
            x1 = min(float(plant["bbox_xyxy"][0]) for plant in group) - spacing * 0.32
            y1 = min(float(plant["bbox_xyxy"][1]) for plant in group) - spacing * 0.32
            x2 = max(float(plant["bbox_xyxy"][2]) for plant in group) + spacing * 0.32
            y2 = max(float(plant["bbox_xyxy"][3]) for plant in group) + spacing * 0.32
            polygon = [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)], [round(x1, 1), round(y2, 1)]]
            centerline = row.get("centerline_points") if isinstance(row.get("centerline_points"), list) else []
            if len(centerline) >= 2:
                start = np.array(centerline[0], dtype=np.float32)
                end = np.array(centerline[1], dtype=np.float32)
                axis = end - start
                axis_norm = float(np.linalg.norm(axis))
                if axis_norm > 1e-6:
                    axis = axis / axis_norm
                    projections = [float(np.dot(np.array(plant["centroid_xy"], dtype=np.float32) - start, axis)) for plant in group]
                    row_start = start + axis * (min(projections) - spacing * 0.45)
                    row_end = start + axis * (max(projections) + spacing * 0.45)
                    polygon = _line_polygon(row_start, row_end, spacing * 0.9, image_shape)
            location = f"{_section_label((float(center_xy[0]), float(center_xy[1])), str(row.get('orientation', 'vertical')), image_shape)} section of {row_id}"
            brown_cluster = any(plant.get("brown_dead_flag") for plant in group)
            avg_weakness = float(np.mean([float(max(plant.get("weakness_confidence", 0.0), plant.get("brown_dead_confidence", 0.0))) for plant in group]))
            evidence_density = float(len(group) / max(1.0, (x2 - x1 + y2 - y1) / max(spacing, 1.0)))
            weak_clusters.append(
                {
                    "weak_cluster_id": _utc_free_id("weak_cluster", len(weak_clusters) + 1),
                    "row_id": row_id,
                    "bed_id": str(row.get("bed_id", "")),
                    "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "polygon": polygon,
                    "center_xy": [round(float(center_xy[0]), 1), round(float(center_xy[1]), 1)],
                    "plant_count": len(group),
                    "avg_weakness_confidence": round(avg_weakness, 3),
                    "evidence_density": round(evidence_density, 3),
                    "confidence": round(float(np.clip(avg_weakness * 0.7 + float(row.get("row_confidence", 0.0)) * 0.3, 0.0, 1.0)), 3),
                    "row_confidence": round(float(row.get("row_confidence", 0.0) or 0.0), 3),
                    "location_description": location,
                    "priority": "HIGH" if brown_cluster or avg_weakness >= 0.72 else "MEDIUM",
                    "reason": (
                        "Brown/dead crown decline and canopy collapse cluster within a validated strawberry row."
                        if brown_cluster
                        else "Declining crown vigor and inconsistent canopy density cluster within a validated strawberry row."
                    ),
                    "temporal_signature": {
                        "row_key": f"{row.get('bed_id', '')}:{row_id}",
                        "cluster_type": "brown_dead" if brown_cluster else "weak_vigor",
                        "plant_count": len(group),
                        "avg_weakness_confidence": round(avg_weakness, 3),
                    },
                }
            )
            row_cluster_count += 1

        if row_cluster_count:
            first_cluster = next(cluster for cluster in weak_clusters if cluster["row_id"] == row_id)
            row_lookup[row_id]["summary"] = (
                f"{row_id} shows declining crown vigor and inconsistent canopy density in the "
                f"{first_cluster['location_description'].split(' section')[0]} section."
                if "Brown/dead" not in first_cluster["reason"]
                else f"{row_id} shows crown decline with brown/dead crown candidates in the {first_cluster['location_description'].split(' section')[0]} section."
            )
            row_lookup[row_id]["weak_cluster_count"] = row_cluster_count
    return weak_clusters


def _detect_missing_gaps(expected_positions: List[Dict[str, Any]], rows: List[Dict[str, Any]], beds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_row: Dict[str, List[Dict[str, Any]]] = {}
    for slot in expected_positions:
        by_row.setdefault(str(slot["row_id"]), []).append(slot)

    row_to_bed = {str(row["row_id"]): str(row["bed_id"]) for row in rows}
    row_to_spacing = {str(row["row_id"]): float(row.get("estimated_spacing_pixels", 24.0) or 24.0) for row in rows}
    row_to_confidence = {str(row["row_id"]): float(row.get("row_confidence", row.get("row_consistency_score", 0.0)) or 0.0) for row in rows}
    row_to_vigor = {str(row["row_id"]): float(row.get("row_vigor_baseline", 0.0) or 0.0) for row in rows}
    gaps: List[Dict[str, Any]] = []

    for row in rows:
        row_id = str(row["row_id"])
        slots = sorted(by_row.get(row_id, []), key=lambda entry: int(entry.get("slot_index", 0)))
        for slot in slots:
            if slot.get("status") != "missing" or not slot.get("gap_candidate"):
                continue
            spacing = row_to_spacing.get(row_id, 24.0)
            center_xy = [float(slot["center_xy"][0]), float(slot["center_xy"][1])]
            radius = max(8.0, min(15.0, spacing * 0.10))
            gaps.append(
                {
                    "gap_id": _utc_free_id("gap", len(gaps) + 1),
                    "row_id": row_id,
                    "bed_id": row_to_bed.get(row_id, ""),
                    "slot_id": str(slot.get("slot_id", "")),
                    "slot_index": int(slot.get("slot_index", 0) or 0),
                    "center_xy": [round(float(center_xy[0]), 1), round(float(center_xy[1]), 1)],
                    "estimated_missing_count": 1,
                    "gap_length_pixels": round(float(spacing), 1),
                    "bbox_xyxy": [float(center_xy[0] - radius), float(center_xy[1] - radius), float(center_xy[0] + radius), float(center_xy[1] + radius)],
                    "location_description": slot.get("location_description", f"Gap candidate in {row_id}"),
                    "neighbor_support_count": int(slot.get("neighbor_support_count", 0) or 0),
                    "left_neighbor_confirmed": bool(slot.get("left_neighbor_confirmed", False)),
                    "right_neighbor_confirmed": bool(slot.get("right_neighbor_confirmed", False)),
                    "edge_clipped": bool(slot.get("edge_clipped", False)),
                    "canopy_presence_ratio": round(float(slot.get("slot_green_ratio", 0.0) or 0.0), 3),
                    "shadow_noise_ratio": round(float(slot.get("slot_dark_ratio", 0.0) or 0.0), 3),
                    "occupancy_class": str(slot.get("occupancy_class", "true_missing_position")),
                    "occupancy_score": round(float(slot.get("occupancy_score", 0.0) or 0.0), 3),
                    "row_confidence": round(row_to_confidence.get(row_id, 0.0), 3),
                    "local_vigor_baseline": round(row_to_vigor.get(row_id, 0.0), 3),
                    "neighbor_comparison": str(slot.get("neighbor_comparison", "")),
                    "confidence": round(float(slot.get("gap_confidence", 0.0) or 0.0), 3),
                    "reason": str(
                        slot.get(
                            "gap_reason",
                            "Expected planting position is empty and neighboring crowns confirm the row spacing pattern.",
                        )
                    ),
                    "temporal_signature": {
                        "row_key": f"{row_to_bed.get(row_id, '')}:{row_id}",
                        "slot_index": int(slot.get("slot_index", 0) or 0),
                        "occupancy_score": round(float(slot.get("occupancy_score", 0.0) or 0.0), 3),
                        "row_confidence": round(row_to_confidence.get(row_id, 0.0), 3),
                    },
                }
            )

    for bed in beds:
        bed["missing_gap_count"] = sum(1 for gap in gaps if str(gap["bed_id"]) == str(bed["bed_id"]))
    return gaps


def _detect_weed_zones(green_mask: np.ndarray, bed_mask: np.ndarray) -> List[Dict[str, Any]]:
    height, width = green_mask.shape[:2]
    non_bed = cv2.bitwise_not(cv2.dilate(bed_mask, np.ones((25, 25), np.uint8)))
    weed_mask = cv2.bitwise_and(green_mask, non_bed)
    weed_mask = cv2.morphologyEx(weed_mask, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    contours, _ = cv2.findContours(weed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(250.0, width * height * 0.0002)
    zones: List[Dict[str, Any]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        zones.append(
            {
                "weed_zone_id": _utc_free_id("weed", len(zones) + 1),
                "bbox_xyxy": [float(x), float(y), float(x + w), float(y + h)],
                "area_pixels": area,
                "pressure": "high" if area > width * height * 0.01 else "medium",
            }
        )
    return zones


def _concern_zones(
    rows: List[Dict[str, Any]],
    plants: List[Dict[str, Any]],
    gaps: List[Dict[str, Any]],
    sparse_zones: List[Dict[str, Any]],
    weak_clusters: List[Dict[str, Any]],
    image_shape: Tuple[int, int],
) -> List[Dict[str, Any]]:
    def row_axis(row: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray] | None:
        centerline = row.get("centerline_points") if isinstance(row.get("centerline_points"), list) else []
        if len(centerline) < 2:
            return None
        start = np.array(centerline[0], dtype=np.float32)
        end = np.array(centerline[1], dtype=np.float32)
        axis = end - start
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-6:
            return None
        return start, axis / norm

    def center_from_bbox(entry: Dict[str, Any]) -> Tuple[float, float]:
        if isinstance(entry.get("center_xy"), list) and len(entry["center_xy"]) >= 2:
            return float(entry["center_xy"][0]), float(entry["center_xy"][1])
        x1, y1, x2, y2 = [float(value) for value in entry.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])]
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    row_issues: Dict[str, List[Dict[str, Any]]] = {str(row.get("row_id", "")): [] for row in rows}
    for plant in plants:
        row_id = str(plant.get("row_id", ""))
        if row_id not in row_issues or (not plant.get("weak_flag") and not plant.get("brown_dead_flag")):
            continue
        confidence = float(max(plant.get("weakness_confidence", 0.0), plant.get("brown_dead_confidence", 0.0)) or 0.0)
        row_issues[row_id].append({"kind": "brown_dead" if plant.get("brown_dead_flag") else "weak_plants", "center": center_from_bbox(plant), "confidence": confidence})
    for gap in gaps:
        row_id = str(gap.get("row_id", ""))
        if row_id in row_issues:
            row_issues[row_id].append({"kind": "missing_gaps", "center": center_from_bbox(gap), "confidence": float(gap.get("confidence", 0.0) or 0.0)})
    for sparse in sparse_zones:
        row_id = str(sparse.get("row_id", ""))
        if row_id in row_issues:
            row_issues[row_id].append({"kind": "sparse_zones", "center": center_from_bbox(sparse), "confidence": float(sparse.get("confidence", 0.0) or 0.0)})
    for cluster in weak_clusters:
        row_id = str(cluster.get("row_id", ""))
        if row_id in row_issues:
            row_issues[row_id].append({"kind": "weak_clusters", "center": center_from_bbox(cluster), "confidence": float(cluster.get("confidence", cluster.get("avg_weakness_confidence", 0.0)) or 0.0)})

    zones: List[Dict[str, Any]] = []
    for row in rows:
        row_id = str(row.get("row_id", ""))
        issues = row_issues.get(row_id, [])
        axis_parts = row_axis(row)
        if not issues or axis_parts is None:
            continue
        start, axis = axis_parts
        spacing = max(16.0, float(row.get("estimated_spacing_pixels", 24.0) or 24.0))
        projected = []
        for issue in issues:
            point = np.array(issue["center"], dtype=np.float32)
            projected.append((float(np.dot(point - start, axis)), issue))
        projected.sort(key=lambda item: item[0])
        groups: List[List[Tuple[float, Dict[str, Any]]]] = []
        current: List[Tuple[float, Dict[str, Any]]] = []
        for projection, issue in projected:
            if not current or projection - current[-1][0] <= spacing * 2.2:
                current.append((projection, issue))
            else:
                groups.append(current)
                current = [(projection, issue)]
        if current:
            groups.append(current)

        for group in groups:
            issue_counts = {
                "weak_plants": sum(1 for _, issue in group if issue["kind"] == "weak_plants"),
                "brown_dead": sum(1 for _, issue in group if issue["kind"] == "brown_dead"),
                "missing_gaps": sum(1 for _, issue in group if issue["kind"] == "missing_gaps"),
                "sparse_zones": sum(1 for _, issue in group if issue["kind"] == "sparse_zones"),
                "weak_clusters": sum(1 for _, issue in group if issue["kind"] == "weak_clusters"),
            }
            raw_score = (
                issue_counts["weak_plants"]
                + issue_counts["brown_dead"] * 2
                + issue_counts["missing_gaps"] * 2
                + issue_counts["sparse_zones"] * 2
                + issue_counts["weak_clusters"] * 2
            )
            if raw_score <= 0:
                continue
            min_projection = min(projection for projection, _ in group) - spacing * 0.85
            max_projection = max(projection for projection, _ in group) + spacing * 0.85
            row_start = start + axis * min_projection
            row_end = start + axis * max_projection
            thickness = max(28.0, spacing * 1.15)
            polygon = _line_polygon(row_start, row_end, thickness, image_shape)
            xs = [point[0] for point in polygon]
            ys = [point[1] for point in polygon]
            confidence = float(np.mean([float(issue["confidence"]) for _, issue in group])) if group else 0.0
            row_confidence = float(row.get("row_confidence", row.get("row_consistency_score", 0.0)) or 0.0)
            evidence_density = float(len(group) / max(1.0, (max_projection - min_projection) / max(spacing, 1.0)))
            confidence_aware_score = raw_score * (0.45 + confidence * 0.35 + row_confidence * 0.20)
            priority = "HIGH" if confidence_aware_score >= 4.0 else "MEDIUM" if confidence_aware_score >= 2.0 else "LOW"
            location_center = ((float(row_start[0]) + float(row_end[0])) / 2.0, (float(row_start[1]) + float(row_end[1])) / 2.0)
            area = float(cv2.contourArea(np.array(polygon, dtype=np.float32)))
            zones.append(
                {
                    "zone_id": _utc_free_id("zone", len(zones) + 1),
                    "row_id": row_id,
                    "bed_id": str(row.get("bed_id", "")),
                    "bbox_xyxy": [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
                    "polygon": polygon,
                    "area_pixels": area,
                    "priority": priority,
                    "confidence": round(float(np.clip(confidence * 0.65 + row_confidence * 0.35, 0.0, 1.0)), 3),
                    "row_confidence": round(row_confidence, 3),
                    "evidence_density": round(evidence_density, 3),
                    "zone_shape": "row_aligned_operational_region",
                    "review_status": "needs_review",
                    "human_reviewed_count": 0,
                    "location_description": f"{_section_label(location_center, str(row.get('orientation', 'vertical')), image_shape)} section of {row_id}",
                    "issue_counts": issue_counts,
                    "reason": "Row-aligned priority zone generated only from row-validated crown, expected-slot, sparse, or weak-cluster evidence.",
                    "temporal_signature": {
                        "row_key": f"{row.get('bed_id', '')}:{row_id}",
                        "issue_counts": issue_counts,
                        "evidence_density": round(evidence_density, 3),
                        "confidence": round(float(np.clip(confidence * 0.65 + row_confidence * 0.35, 0.0, 1.0)), 3),
                    },
                }
            )
    return zones


def _bbox_intersects(first: List[float], second: List[float]) -> bool:
    return not (first[2] < second[0] or second[2] < first[0] or first[3] < second[1] or second[3] < first[1])


def _draw_annotation(
    image: np.ndarray,
    beds: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    plants: List[Dict[str, Any]],
    expected_positions: List[Dict[str, Any]],
    gaps: List[Dict[str, Any]],
    sparse_zones: List[Dict[str, Any]],
    weeds: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
) -> np.ndarray:
    annotated = image.copy()
    for bed in beds:
        points = np.array(bed["polygon"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [points], True, (255, 180, 40), 3)
        x1, y1, _, _ = [int(round(value)) for value in bed["bbox_xyxy"]]
        cv2.putText(annotated, bed["bed_id"], (x1 + 6, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 180, 40), 2)
    for row in rows:
        if not isinstance(row.get("centerline_points"), list) or len(row["centerline_points"]) < 2:
            continue
        start, end = row["centerline_points"][:2]
        cv2.line(
            annotated,
            (int(round(start[0])), int(round(start[1]))),
            (int(round(end[0])), int(round(end[1]))),
            (255, 240, 70),
            2,
        )
    for plant in plants:
        cx, cy = [int(round(value)) for value in plant["centroid_xy"]]
        color = (0, 220, 0)
        if plant.get("weak_flag"):
            color = (0, 220, 255)
        if plant.get("brown_dead_flag"):
            color = (0, 120, 255)
        cv2.circle(annotated, (cx, cy), 10, color, 2)
    for slot in expected_positions:
        cx, cy = [int(round(value)) for value in slot["center_xy"]]
        if slot.get("status") == "missing":
            if slot.get("gap_candidate"):
                cv2.drawMarker(annotated, (cx, cy), (40, 60, 255), cv2.MARKER_DIAMOND, 14, 2)
            else:
                cv2.circle(annotated, (cx, cy), 6, (170, 190, 210), 1)
        elif slot.get("status") == "weak":
            cv2.circle(annotated, (cx, cy), 8, (0, 200, 255), 2)
    for gap in gaps:
        cx, cy = [int(round(value)) for value in gap["center_xy"]]
        cv2.drawMarker(annotated, (cx, cy), (20, 30, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
    for sparse in sparse_zones:
        if isinstance(sparse.get("polygon"), list) and len(sparse["polygon"]) >= 3:
            points = np.array(sparse["polygon"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [points], True, (255, 80, 180), 2)
        else:
            x1, y1, x2, y2 = [int(round(value)) for value in sparse["bbox_xyxy"]]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 80, 180), 2)
    for weed in weeds:
        x1, y1, x2, y2 = [int(round(value)) for value in weed["bbox_xyxy"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (180, 80, 255), 2)
    for zone in zones:
        x1, y1, _, _ = [int(round(value)) for value in zone["bbox_xyxy"]]
        if isinstance(zone.get("polygon"), list) and len(zone["polygon"]) >= 3:
            points = np.array(zone["polygon"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [points], True, (40, 40, 255), 4)
        else:
            x1, y1, x2, y2 = [int(round(value)) for value in zone["bbox_xyxy"]]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 40, 255), 4)
        cv2.putText(annotated, zone["priority"], (x1 + 8, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 255), 2)
    return annotated


def _occupancy_heatmap(
    image: np.ndarray,
    rows: List[Dict[str, Any]],
    expected_positions: List[Dict[str, Any]],
    sparse_zones: List[Dict[str, Any]],
) -> np.ndarray:
    overlay = image.copy()
    tint = np.zeros_like(image)
    for sparse in sparse_zones:
        x1, y1, x2, y2 = [int(round(value)) for value in sparse["bbox_xyxy"]]
        cv2.rectangle(tint, (x1, y1), (x2, y2), (70, 60, 240), -1)
    overlay = cv2.addWeighted(overlay, 1.0, tint, 0.18, 0.0)
    for row in rows:
        if not isinstance(row.get("centerline_points"), list) or len(row["centerline_points"]) < 2:
            continue
        start, end = row["centerline_points"][:2]
        cv2.line(
            overlay,
            (int(round(start[0])), int(round(start[1]))),
            (int(round(end[0])), int(round(end[1]))),
            (255, 235, 120),
            2,
        )
    for slot in expected_positions:
        cx, cy = [int(round(value)) for value in slot["center_xy"]]
        status = str(slot.get("status", "missing"))
        color = (255, 220, 120)
        if status == "occupied":
            color = (60, 220, 120)
        elif status == "weak":
            color = (0, 205, 255)
        elif slot.get("gap_candidate"):
            color = (40, 80, 255)
        else:
            color = (165, 180, 200)
        cv2.circle(overlay, (cx, cy), 7, color, -1)
        cv2.circle(overlay, (cx, cy), 9, (15, 20, 35), 1)
    return overlay


def _vigor_heatmap(
    image: np.ndarray,
    rows: List[Dict[str, Any]],
    plants: List[Dict[str, Any]],
    weak_clusters: List[Dict[str, Any]],
) -> np.ndarray:
    overlay = image.copy()
    tint = np.zeros_like(image)
    for cluster in weak_clusters:
        color = (100, 70, 230) if cluster.get("priority") == "HIGH" else (80, 110, 210)
        if isinstance(cluster.get("polygon"), list) and len(cluster["polygon"]) >= 3:
            points = np.array(cluster["polygon"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(tint, [points], color)
        else:
            x1, y1, x2, y2 = [int(round(value)) for value in cluster["bbox_xyxy"]]
            cv2.rectangle(tint, (x1, y1), (x2, y2), color, -1)
    overlay = cv2.addWeighted(overlay, 1.0, tint, 0.2, 0.0)
    for row in rows:
        if not isinstance(row.get("centerline_points"), list) or len(row["centerline_points"]) < 2:
            continue
        start, end = row["centerline_points"][:2]
        cv2.line(
            overlay,
            (int(round(start[0])), int(round(start[1]))),
            (int(round(end[0])), int(round(end[1]))),
            (255, 235, 120),
            2,
        )
        label_point = (int(round(start[0])) + 8, int(round(start[1])) + 18)
        cv2.putText(
            overlay,
            f"{row.get('row_id', 'row')} base {float(row.get('row_vigor_baseline', 0.0)):.2f} conf {float(row.get('row_confidence', 0.0)):.2f}",
            label_point,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 240, 255),
            1,
        )
    for plant in plants:
        cx, cy = [int(round(value)) for value in plant["centroid_xy"]]
        if plant.get("brown_dead_flag"):
            color = (20, 110, 255)
        else:
            vigor = float(plant.get("relative_vigor_score", 0.0))
            color = (
                60,
                int(220 * max(0.0, vigor)),
                int(255 * (1.0 - vigor)),
            )
        radius = 7 if plant.get("weak_flag") or plant.get("brown_dead_flag") else 5
        cv2.circle(overlay, (cx, cy), radius, color, -1)
        if plant.get("weak_flag") or plant.get("brown_dead_flag"):
            cv2.circle(overlay, (cx, cy), radius + 3, (255, 255, 255), 1)
    return overlay


def _report_summary(
    beds: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    plants: List[Dict[str, Any]],
    expected_positions: List[Dict[str, Any]],
    gaps: List[Dict[str, Any]],
    sparse_zones: List[Dict[str, Any]],
    weeds: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
    weak_clusters: List[Dict[str, Any]],
) -> str:
    weak_count = sum(1 for row in plants if row.get("weak_flag"))
    brown_count = sum(1 for row in plants if row.get("brown_dead_flag"))
    high_zones = sum(1 for row in zones if row.get("priority") == "HIGH")
    occupied_slots = sum(1 for slot in expected_positions if slot.get("status") != "missing")
    expected_slots = len(expected_positions)
    lines = [
        "RGB visual inspection summary",
        f"Strawberry planted beds detected: {len(beds)}",
        f"Row models inferred: {len(rows)}",
        f"Plants counted: {len(plants)}",
        f"Expected crown positions: {expected_slots} ({occupied_slots} occupied/weak, {max(0, expected_slots - occupied_slots)} empty expected slots)",
        f"Confirmed missing plant gaps: {len(gaps)}",
        f"Weak/small plants: {weak_count}",
        f"Brown/dead crown candidates: {brown_count}",
        f"Row-level weak clusters: {len(weak_clusters)}",
        f"Sparse canopy zones: {len(sparse_zones)}",
        f"Weed-pressure zones: {len(weeds)}",
        f"Priority inspection zones: {len(zones)} ({high_zones} high)",
    ]
    for row in rows[:3]:
        lines.append(f"- {row.get('summary', '')}")
    if zones:
        lines.append("Recommended first inspection: review HIGH priority zones, then MEDIUM zones with missing gaps or brown/dead crown markers.")
    else:
        lines.append("Recommended first inspection: no clustered RGB concern zone detected; spot-check strawberry planted beds with low plant counts.")
    return "\n".join(lines)


def run_rgb_inspection(paths: CasePaths, image_path: Path) -> Dict[str, Any]:
    output_dir = paths.qc_dir / "rgb_inspection"
    output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable RGB image: {image_path}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    green_mask = _mask_for_green(hsv)
    beds, bed_mask = _detect_beds(image, hsv, green_mask)
    brown_mask = _mask_for_brown(hsv)
    plants = _detect_plants(green_mask, brown_mask, beds, bed_mask, image)
    rows, expected_positions, sparse_zones = _build_row_models(plants, beds, green_mask, image)
    gaps = _detect_missing_gaps(expected_positions, rows, beds)
    weak_clusters = _detect_weak_clusters(plants, rows, image.shape[:2])
    weed_zones = _detect_weed_zones(green_mask, bed_mask)
    concern_zones = _concern_zones(rows, plants, gaps, sparse_zones, weak_clusters, image.shape[:2])
    annotated = _draw_annotation(image, beds, rows, plants, expected_positions, gaps, sparse_zones, weed_zones, concern_zones)
    occupancy_heatmap = _occupancy_heatmap(image, rows, expected_positions, sparse_zones)
    vigor_heatmap = _vigor_heatmap(image, rows, plants, weak_clusters)

    annotated_path = output_dir / "rgb_annotated.jpg"
    bed_mask_path = output_dir / "bed_mask.png"
    green_mask_path = output_dir / "green_mask.png"
    occupancy_heatmap_path = output_dir / "occupancy_heatmap.png"
    vigor_heatmap_path = output_dir / "vigor_heatmap.png"
    report_path = output_dir / "farmer_summary.md"
    json_path = output_dir / "rgb_inspection.json"
    cv2.imwrite(str(annotated_path), annotated)
    cv2.imwrite(str(bed_mask_path), bed_mask)
    cv2.imwrite(str(green_mask_path), green_mask)
    cv2.imwrite(str(occupancy_heatmap_path), occupancy_heatmap)
    cv2.imwrite(str(vigor_heatmap_path), vigor_heatmap)

    summary = _report_summary(beds, rows, plants, expected_positions, gaps, sparse_zones, weed_zones, concern_zones, weak_clusters)
    temporal_ready = {
        "status": "ready_for_previous_flight_comparison",
        "row_key_strategy": "bed_id:row_id with expected crown slots and row-level vigor baselines",
        "row_count": len(rows),
        "metrics": [
            {
                "row_key": row.get("temporal_signature", {}).get("row_key", f"{row.get('bed_id', '')}:{row.get('row_id', '')}"),
                "occupancy_density": row.get("occupancy_density", 0.0),
                "row_vigor_baseline": row.get("row_vigor_baseline", 0.0),
                "confirmed_gap_count": row.get("confirmed_gap_count", 0),
                "weak_slot_count": row.get("weak_slot_count", 0),
                "row_confidence": row.get("row_confidence", row.get("row_consistency_score", 0.0)),
            }
            for row in rows
        ],
    }
    report_path.write_text(summary + "\n", encoding="utf-8")
    result = {
        "status": "complete",
        "inspection_goal": "visible_rgb_triage",
        "bed_definition": "strawberry_plant_occupied_bed",
        "bed_detection_policy": "canopy_first_alignment",
        "mulch_only_policy": "reject_reflective_or_dark_mulch_without_repeated_green_crown_clusters",
        "annotated_path": str(annotated_path),
        "bed_mask_path": str(bed_mask_path),
        "green_mask_path": str(green_mask_path),
        "occupancy_heatmap_path": str(occupancy_heatmap_path),
        "vigor_heatmap_path": str(vigor_heatmap_path),
        "report_summary_path": str(report_path),
        "farmer_summary": summary,
        "beds": beds,
        "rows": rows,
        "plants": plants,
        "expected_positions": expected_positions,
        "missing_gaps": gaps,
        "weak_clusters": weak_clusters,
        "sparse_zones": sparse_zones,
        "weed_zones": weed_zones,
        "concern_zones": concern_zones,
        "temporal_ready": temporal_ready,
        "counts": {
            "beds": len(beds),
            "rows": len(rows),
            "plants": len(plants),
            "expected_positions": len(expected_positions),
            "missing_gaps": len(gaps),
            "weak_plants": sum(1 for row in plants if row.get("weak_flag")),
            "brown_dead_crowns": sum(1 for row in plants if row.get("brown_dead_flag")),
            "weak_clusters": len(weak_clusters),
            "sparse_zones": len(sparse_zones),
            "weed_zones": len(weed_zones),
            "concern_zones": len(concern_zones),
        },
        "notes": [
            "RGB-only heuristic evidence for operator triage.",
            "A strawberry bed means the plant-occupied row/zone inferred from crown/canopy clusters, not bare mulch.",
            "Rows are inferred from aligned crown patterns and used to estimate expected crown spacing.",
            "Missing plants are flagged only from expected planting positions with low canopy evidence and row-neighbor confirmation.",
            "Weak plants are scored relative to neighboring crowns in the same row, not from isolated small green blobs.",
            "Brown/dead crown candidates are evaluated only within validated strawberry crown/row context, not from inter-row brown texture.",
            "Sparse canopy zones are generated from row occupancy density and weak-crown clustering.",
            "Priority inspection zones are generated only from row-validated crown, expected-slot, gap, sparse, and weak-cluster evidence.",
            "Weed pressure remains a separate off-row evidence layer and does not create strawberry crown priority zones by itself.",
            "Mulch-only or low plant-density regions are rejected as strawberry beds.",
            "This is not a disease diagnosis.",
            "Pixel measurements are uncalibrated until GSD or scale calibration is supplied.",
        ],
    }
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["json_path"] = str(json_path)
    return result
