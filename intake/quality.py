"""Image quality checks for descent intake."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import cv2
import numpy as np

from level_c_app.intake.select_frame import compute_laplacian_variance


@dataclass
class QualityCheckResult:
    """Result of validating whether a frame is usable."""

    passed: bool
    reason: str | None
    metrics: Dict[str, Any]


def _estimate_glare_ratio(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glare_pixels = np.count_nonzero(gray >= 250)
    return float(glare_pixels / gray.size)


def assess_frame_quality(
    image_path: str,
    min_laplacian_variance: float,
    min_brightness: float,
    max_brightness: float,
) -> QualityCheckResult:
    """Check readability, blur, brightness, and extreme glare."""

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return QualityCheckResult(
            passed=False,
            reason="unreadable",
            metrics={},
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = compute_laplacian_variance(image_path)
    glare_ratio = _estimate_glare_ratio(image)

    metrics = {
        "brightness": brightness,
        "laplacian_variance": sharpness,
        "glare_ratio": glare_ratio,
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
    }

    if sharpness < min_laplacian_variance:
        return QualityCheckResult(False, "blurry", metrics)
    if brightness < min_brightness:
        return QualityCheckResult(False, "too_dark", metrics)
    if brightness > max_brightness:
        return QualityCheckResult(False, "extreme_glare", metrics)
    if glare_ratio > 0.25:
        return QualityCheckResult(False, "extreme_glare", metrics)

    return QualityCheckResult(True, None, metrics)
