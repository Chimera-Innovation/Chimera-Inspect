"""SAM 2 segmentation interface plus fallback implementation."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency path
    torch = None


@dataclass
class CandidateMask:
    """Raw region proposal returned from segmentation."""

    region_id: str
    mask: np.ndarray
    bbox_xyxy: List[int]
    area_ratio: float
    fragmentation_score: float
    mask_quality: float


@dataclass
class SAMRunnerConfig:
    """Configuration for SAM 2 exhaustive image segmentation."""

    backend: str = "sam2"
    repo_path: str = "/mnt/d/sam2"
    checkpoint_path: str = "/mnt/d/sam2/checkpoints/sam2.1_hiera_large.pt"
    config_path: str = "/mnt/d/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"
    device: str = "cpu"
    points_per_side: int = 6
    pred_iou_threshold: float = 0.70
    stability_score_threshold: float = 0.70
    allow_mock_fallback: bool = True


class BaseSAMRunner:
    """Interface for exhaustive segmentation backends."""

    def segment(self, image_path: str) -> List[CandidateMask]:
        raise NotImplementedError


class StubSAMRunner(BaseSAMRunner):
    """Fallback segmentation using color and grid proposals."""

    def segment(self, image_path: str) -> List[CandidateMask]:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to read image for segmentation: {image_path}")

        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        vegetation_mask = cv2.inRange(hsv, (25, 20, 20), (95, 255, 255)) > 0

        masks: List[CandidateMask] = []
        masks.extend(self._extract_contour_masks(vegetation_mask, width, height))
        masks.extend(self._extract_grid_masks(image, width, height, start_index=len(masks)))
        return masks

    def _extract_contour_masks(self, vegetation_mask: np.ndarray, width: int, height: int) -> List[CandidateMask]:
        mask_u8 = vegetation_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        proposals: List[CandidateMask] = []
        total_pixels = float(width * height)
        contour_count = max(len(contours), 1)
        for idx, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            candidate = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(candidate, [contour], contourIdx=-1, color=1, thickness=-1)
            area_ratio = float(np.count_nonzero(candidate) / total_pixels)
            fragmentation_score = float(1.0 / contour_count)
            mask_quality = float(min(1.0, area_ratio * 10.0 + 0.2))
            proposals.append(
                CandidateMask(
                    region_id=f"sam_region_{idx}",
                    mask=candidate.astype(bool),
                    bbox_xyxy=[int(x), int(y), int(x + w), int(y + h)],
                    area_ratio=area_ratio,
                    fragmentation_score=fragmentation_score,
                    mask_quality=mask_quality,
                )
            )
        return proposals

    def _extract_grid_masks(self, image: np.ndarray, width: int, height: int, start_index: int) -> List[CandidateMask]:
        proposals: List[CandidateMask] = []
        total_pixels = float(width * height)
        step_x = max(width // 3, 1)
        step_y = max(height // 3, 1)

        idx = start_index
        for row in range(0, height, step_y):
            for col in range(0, width, step_x):
                x2 = min(col + step_x, width)
                y2 = min(row + step_y, height)
                region = image[row:y2, col:x2]
                if region.size == 0:
                    continue
                green_mean = float(np.mean(region[:, :, 1]))
                if green_mean < 40:
                    continue
                mask = np.zeros((height, width), dtype=bool)
                mask[row:y2, col:x2] = True
                area_ratio = float(np.count_nonzero(mask) / total_pixels)
                proposals.append(
                    CandidateMask(
                        region_id=f"sam_region_{idx}",
                        mask=mask,
                        bbox_xyxy=[int(col), int(row), int(x2), int(y2)],
                        area_ratio=area_ratio,
                        fragmentation_score=0.0,
                        mask_quality=float(min(1.0, 0.3 + green_mean / 255.0)),
                    )
                )
                idx += 1
        return proposals


class SAM2Runner(BaseSAMRunner):
    """Exhaustive point-grid segmentation using the local Meta SAM 2 repo."""

    def __init__(self, config: SAMRunnerConfig) -> None:
        if torch is None:
            raise RuntimeError("SAM 2 requires PyTorch.")
        self.config = config
        self.repo_path = Path(config.repo_path).resolve()
        self.checkpoint_path = Path(config.checkpoint_path).resolve()
        self.config_path = Path(config.config_path).resolve()
        if not self.repo_path.exists():
            raise FileNotFoundError(f"SAM 2 repo not found: {self.repo_path}")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"SAM 2 checkpoint not found: {self.checkpoint_path}")
        if not self.config_path.exists():
            raise FileNotFoundError(f"SAM 2 config not found: {self.config_path}")

        import sys

        repo_path_str = str(self.repo_path)
        if repo_path_str not in sys.path:
            sys.path.insert(0, repo_path_str)

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = torch.device(config.device)
        config_name = self._normalize_config_name()
        sam_model = build_sam2(config_name, str(self.checkpoint_path), device=self.device.type)
        self.predictor = SAM2ImagePredictor(sam_model)

    def _normalize_config_name(self) -> str:
        """Convert a filesystem config path into the Hydra config name SAM 2 expects."""

        package_root = self.repo_path / "sam2"
        try:
            relative = self.config_path.relative_to(package_root)
            return relative.as_posix()
        except ValueError:
            return self.config_path.as_posix()

    def segment(self, image_path: str) -> List[CandidateMask]:
        image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Unable to read image for segmentation: {image_path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_bgr.shape[:2]
        self.predictor.set_image(image_rgb)
        proposals: List[CandidateMask] = []

        inference_context = torch.inference_mode()
        autocast_context = self._autocast_context()
        with inference_context, autocast_context:
            for point_index, point in enumerate(self._build_grid_points(width, height)):
                point_coords = np.array([[point[0], point[1]]], dtype=np.float32)
                point_labels = np.array([1], dtype=np.int32)
                masks, scores, _logits = self.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                )
                for mask_index, (mask, score) in enumerate(zip(masks, scores)):
                    mask_bool = mask.astype(bool)
                    area_ratio = float(np.count_nonzero(mask_bool) / float(width * height))
                    if area_ratio <= 0.0:
                        continue
                    stability = self._stability_score(mask_bool)
                    if float(score) < self.config.pred_iou_threshold:
                        continue
                    if stability < self.config.stability_score_threshold:
                        continue
                    bbox = self._bbox_from_mask(mask_bool)
                    if bbox is None:
                        continue
                    proposals.append(
                        CandidateMask(
                            region_id=f"sam_region_{point_index}_{mask_index}",
                            mask=mask_bool,
                            bbox_xyxy=bbox,
                            area_ratio=area_ratio,
                            fragmentation_score=self._fragmentation_score(mask_bool),
                            mask_quality=float(score),
                        )
                    )
        return self._deduplicate(proposals)

    def _autocast_context(self) -> Any:
        if self.device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def _build_grid_points(self, width: int, height: int) -> List[List[int]]:
        xs = np.linspace(width * 0.08, width * 0.92, num=max(self.config.points_per_side, 2))
        ys = np.linspace(height * 0.08, height * 0.92, num=max(self.config.points_per_side, 2))
        return [[int(x), int(y)] for y in ys for x in xs]

    def _bbox_from_mask(self, mask: np.ndarray) -> Optional[List[int]]:
        ys, xs = np.where(mask)
        if xs.size == 0 or ys.size == 0:
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    def _fragmentation_score(self, mask: np.ndarray) -> float:
        components, _labels = cv2.connectedComponents(mask.astype(np.uint8))
        return float(max(0, components - 2) / max(np.count_nonzero(mask), 1))

    def _stability_score(self, mask: np.ndarray) -> float:
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask_u8 = mask.astype(np.uint8)
        eroded = cv2.erode(mask_u8, kernel, iterations=1)
        dilated = cv2.dilate(mask_u8, kernel, iterations=1)
        union = np.count_nonzero(dilated | eroded)
        if union == 0:
            return 0.0
        intersection = np.count_nonzero(dilated & eroded)
        return float(intersection / union)

    def _deduplicate(self, candidates: List[CandidateMask]) -> List[CandidateMask]:
        unique: List[CandidateMask] = []
        seen: List[np.ndarray] = []
        for candidate in sorted(candidates, key=lambda item: item.mask_quality, reverse=True):
            if any(self._iou(candidate.mask, existing) > 0.95 for existing in seen):
                continue
            unique.append(candidate)
            seen.append(candidate.mask)
        return unique

    def _iou(self, left: np.ndarray, right: np.ndarray) -> float:
        intersection = np.count_nonzero(left & right)
        union = np.count_nonzero(left | right)
        if union == 0:
            return 0.0
        return float(intersection / union)


def build_sam_runner(settings: Dict[str, Any]) -> BaseSAMRunner:
    """Create the configured SAM backend."""

    config = SAMRunnerConfig(
        backend=str(settings.get("sam_backend", "sam2")),
        repo_path=str(settings.get("sam2_repo_path", "/mnt/d/sam2")),
        checkpoint_path=str(settings.get("sam2_checkpoint_path", "/mnt/d/sam2/checkpoints/sam2.1_hiera_large.pt")),
        config_path=str(settings.get("sam2_config_path", "/mnt/d/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml")),
        device=str(settings.get("sam_device", "cpu")),
        points_per_side=int(settings.get("sam_points_per_side", 6)),
        pred_iou_threshold=float(settings.get("sam_pred_iou_threshold", 0.70)),
        stability_score_threshold=float(settings.get("sam_stability_score_threshold", 0.70)),
        allow_mock_fallback=bool(settings.get("allow_mock_fallback", True)),
    )
    try:
        if config.backend.lower() == "sam2":
            return SAM2Runner(config)
        return StubSAMRunner()
    except Exception:
        if config.allow_mock_fallback:
            return StubSAMRunner()
        raise
