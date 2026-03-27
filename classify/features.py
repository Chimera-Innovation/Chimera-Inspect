"""Visual feature extraction for accepted crops/regions."""

from __future__ import annotations

import cv2
import numpy as np

from level_c_app.api.schemas import VisualFindings


def _masked_hsv(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return hsv[mask]


def _count_spots(masked_hsv: np.ndarray) -> int:
    if masked_hsv.size == 0:
        return 0
    dark_spots = np.logical_and(masked_hsv[:, 2] < 90, masked_hsv[:, 1] > 50)
    return int(np.count_nonzero(dark_spots) // 50)


def _edge_burn(image: np.ndarray, mask: np.ndarray) -> float:
    edges = cv2.Canny(image, 80, 160)
    edge_pixels = edges[mask]
    if edge_pixels.size == 0:
        return 0.0
    return float(np.mean(edge_pixels > 0))


def _texture_anomaly(gray_image: np.ndarray, mask: np.ndarray) -> float:
    values = gray_image[mask]
    if values.size == 0:
        return 0.0
    return float(max(0.0, min(1.0, np.std(values) / 64.0)))


def _green_uniformity(masked_hsv: np.ndarray) -> float:
    if masked_hsv.size == 0:
        return 0.0
    hue = masked_hsv[:, 0].astype(np.float32)
    spread = float(np.std(hue))
    return float(max(0.0, 1.0 - min(spread / 40.0, 1.0)))


def _synthetic_ndvi(image: np.ndarray, mask: np.ndarray) -> float:
    """Return an RGB-derived vegetation proxy, not true NDVI."""

    if not np.any(mask):
        return 0.0

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    denominator = green + red + 1e-6
    proxy = (green - red) / denominator
    values = proxy[mask]
    if values.size == 0:
        return 0.0
    return float(np.clip(np.mean(values), -1.0, 1.0))


def compute_visual_findings(image: np.ndarray, mask: np.ndarray) -> VisualFindings:
    """Compute the fixed set of visual findings for a region."""

    masked_hsv = _masked_hsv(image, mask)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if masked_hsv.size == 0:
        return VisualFindings(
            yellow_ratio=0.0,
            brown_ratio=0.0,
            spot_count=0,
            edge_burn_score=0.0,
            texture_anomaly_score=0.0,
            green_uniformity_score=0.0,
            synthetic_ndvi_score=0.0,
        )

    hue = masked_hsv[:, 0]
    val = masked_hsv[:, 2]

    yellow_ratio = float(np.mean(np.logical_and(hue >= 18, hue <= 40)))
    brown_ratio = float(np.mean(np.logical_and.reduce((hue >= 5, hue <= 20, val < 180))))
    spot_count = _count_spots(masked_hsv)
    edge_burn_score = _edge_burn(image, mask)
    texture_anomaly_score = _texture_anomaly(gray, mask)
    green_uniformity_score = _green_uniformity(masked_hsv)
    synthetic_ndvi_score = _synthetic_ndvi(image, mask)

    return VisualFindings(
        yellow_ratio=yellow_ratio,
        brown_ratio=brown_ratio,
        spot_count=spot_count,
        edge_burn_score=edge_burn_score,
        texture_anomaly_score=texture_anomaly_score,
        green_uniformity_score=green_uniformity_score,
        synthetic_ndvi_score=synthetic_ndvi_score,
    )
