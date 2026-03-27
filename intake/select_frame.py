"""Frame selection utilities for descent image intake."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2


def compute_laplacian_variance(image_path: str) -> float:
    """Return Laplacian variance as a simple sharpness score."""

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def select_sharpest_frame(image_paths: Iterable[str]) -> Tuple[str, str]:
    """Select the sharpest frame from one or more paths."""

    candidates = list(image_paths)
    if not candidates:
        raise ValueError("At least one image path is required.")

    scored_paths = [(path, compute_laplacian_variance(path)) for path in candidates]
    selected_path, _ = max(scored_paths, key=lambda item: item[1])
    frame_id = Path(selected_path).stem
    return selected_path, frame_id
