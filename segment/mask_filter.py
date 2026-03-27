"""Filtering logic for raw segmentation masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from level_c_app.segment.sam_runner import CandidateMask


@dataclass
class AcceptedRegion:
    """Mask accepted after basic filtering checks."""

    region_id: str
    mask: np.ndarray
    bbox_xyxy: List[int]
    area_ratio: float
    fragmentation_score: float
    mask_quality: float
    vegetation_score: float
    shape_score: float


def _shape_sanity(mask: np.ndarray, bbox_xyxy: List[int]) -> float:
    x1, y1, x2, y2 = bbox_xyxy
    bbox_area = max((x2 - x1) * (y2 - y1), 1)
    mask_area = int(np.count_nonzero(mask))
    fill_ratio = mask_area / bbox_area
    return float(max(0.0, min(1.0, fill_ratio)))


def _vegetation_likeness(image: np.ndarray, mask: np.ndarray) -> float:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masked = hsv[mask]
    if masked.size == 0:
        return 0.0
    hue = masked[:, 0]
    sat = masked[:, 1]
    vegetation_pixels = np.logical_and(hue >= 25, hue <= 95)
    healthy_saturation = sat >= 25
    score = np.mean(np.logical_and(vegetation_pixels, healthy_saturation))
    return float(score)


def filter_masks(
    image: np.ndarray,
    candidates: List[CandidateMask],
    min_mask_area_ratio: float,
    max_mask_area_ratio: float,
    max_fragmentation_score: float,
) -> List[AcceptedRegion]:
    """Filter masks by area, fragmentation, shape sanity, and vegetation likeness."""

    accepted: List[AcceptedRegion] = []
    for candidate in candidates:
        if candidate.area_ratio < min_mask_area_ratio:
            continue
        if candidate.area_ratio > max_mask_area_ratio:
            continue
        if candidate.fragmentation_score > max_fragmentation_score:
            continue

        shape_score = _shape_sanity(candidate.mask, candidate.bbox_xyxy)
        if shape_score < 0.15:
            continue

        vegetation_score = _vegetation_likeness(image, candidate.mask)
        if vegetation_score < 0.10:
            continue

        accepted.append(
            AcceptedRegion(
                region_id=candidate.region_id,
                mask=candidate.mask,
                bbox_xyxy=candidate.bbox_xyxy,
                area_ratio=candidate.area_ratio,
                fragmentation_score=candidate.fragmentation_score,
                mask_quality=candidate.mask_quality,
                vegetation_score=vegetation_score,
                shape_score=shape_score,
            )
        )

    return accepted
