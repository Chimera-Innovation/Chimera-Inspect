#!/usr/bin/env python3
"""
Utilities for estimating the strawberry bed / plant-row region of interest.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _clip_box(left: int, top: int, right: int, bottom: int, width: int, height: int) -> tuple[int, int, int, int]:
    left = max(0, min(width, left))
    top = max(0, min(height, top))
    right = max(left, min(width, right))
    bottom = max(top, min(height, bottom))
    return left, top, right, bottom


def _rect_mask(height: int, width: int, left: int, top: int, right: int, bottom: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def estimate_bed_row_roi_mask(
    image_rgb: np.ndarray,
    semantic_mask: np.ndarray,
    roi_margin_ratio: float = 0.12,
    detached_margin_ratio: float = 0.18,
    min_foreground_px: int = 64,
    detached_class_id: Optional[int] = None,
) -> np.ndarray:
    """
    Estimate the part of the frame connected to the plastic bed / plant row.

    The current heuristic is intentionally simple and stable:
    - find the envelope of labeled plant pixels
    - expand it to cover the bed lane around the plant
    - include a slightly larger margin around detached-fruit pixels
    """

    _ = image_rgb
    height, width = semantic_mask.shape[:2]
    foreground = semantic_mask > 0
    if int(np.count_nonzero(foreground)) < max(1, min_foreground_px):
        return np.ones((height, width), dtype=bool)

    ys, xs = np.where(foreground)
    x_margin = max(12, int(round(width * max(0.0, roi_margin_ratio))))
    y_margin = max(12, int(round(height * max(0.0, roi_margin_ratio))))
    left, top, right, bottom = _clip_box(
        int(xs.min()) - x_margin,
        int(ys.min()) - y_margin,
        int(xs.max()) + x_margin + 1,
        int(ys.max()) + y_margin + 1,
        width,
        height,
    )
    roi_mask = _rect_mask(height, width, left, top, right, bottom)

    if detached_class_id is not None and int(np.count_nonzero(semantic_mask == detached_class_id)) > 0:
        detached = semantic_mask == detached_class_id
        det_ys, det_xs = np.where(detached)
        det_margin = max(16, int(round(max(height, width) * max(0.0, detached_margin_ratio))))
        dleft, dtop, dright, dbottom = _clip_box(
            int(det_xs.min()) - det_margin,
            int(det_ys.min()) - det_margin,
            int(det_xs.max()) + det_margin + 1,
            int(det_ys.max()) + det_margin + 1,
            width,
            height,
        )
        roi_mask |= _rect_mask(height, width, dleft, dtop, dright, dbottom)

    kernel_w = max(5, int(round(width * 0.03)))
    kernel_h = max(5, int(round(height * 0.03)))
    if kernel_w % 2 == 0:
        kernel_w += 1
    if kernel_h % 2 == 0:
        kernel_h += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_w, kernel_h))
    roi_mask = cv2.morphologyEx((roi_mask.astype(np.uint8) * 255), cv2.MORPH_CLOSE, kernel) > 0
    return roi_mask
