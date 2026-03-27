"""Helpers for saving pipeline artifacts to disk."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from level_c_app.storage.paths import ArtifactPaths


def save_selected_frame(source_path: str, frame_id: str, paths: ArtifactPaths) -> str:
    """Copy the selected frame into the selected artifact directory."""

    target = paths.selected_dir / f"{frame_id}{Path(source_path).suffix}"
    shutil.copy2(source_path, target)
    return str(target)


def save_rejected_frame(source_path: str, frame_id: str, paths: ArtifactPaths) -> str:
    """Copy rejected frames for auditability."""

    target = paths.rejected_dir / f"{frame_id}{Path(source_path).suffix}"
    shutil.copy2(source_path, target)
    return str(target)


def save_binary_mask(mask: np.ndarray, name: str, paths: ArtifactPaths) -> str:
    """Persist a binary mask as an image."""

    mask_u8 = mask.astype(np.uint8) * 255
    target = paths.masks_dir / f"{name}.png"
    cv2.imwrite(str(target), mask_u8)
    return str(target)


def save_overlay(image: np.ndarray, mask: np.ndarray, name: str, paths: ArtifactPaths) -> str:
    """Save an overlay with the mask highlighted."""

    overlay = image.copy()
    overlay[mask] = (0.4 * overlay[mask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    target = paths.overlays_dir / f"{name}.png"
    cv2.imwrite(str(target), overlay)
    return str(target)


def save_crop(image: np.ndarray, bbox_xyxy: list[int], name: str, paths: ArtifactPaths) -> str:
    """Save a region crop based on its bounding box."""

    x1, y1, x2, y2 = bbox_xyxy
    crop = image[y1:y2, x1:x2]
    target = paths.crops_dir / f"{name}.png"
    cv2.imwrite(str(target), crop)
    return str(target)


def save_result_json(payload: Dict[str, Any], name: str, paths: ArtifactPaths) -> str:
    """Persist the final structured result."""

    target = paths.results_dir / f"{name}.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(target)
