#!/usr/bin/env python3
"""
Strawberry semantic segmentation dataset loader.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from bed_row_roi import estimate_bed_row_roi_mask
from strawberry_corrections import apply_roi_corrections, load_correction_map


@dataclass
class SampleSpec:
    image_path: Path
    mask_path: Path
    sample_kind: str
    crop_box: Optional[Tuple[int, int, int, int]] = None
    object_class_id: Optional[int] = None
    object_class_name: Optional[str] = None
    component_area: Optional[int] = None
    source_image_id: Optional[str] = None


def normalize_class_name(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def load_class_map(class_map_path: Optional[Path]) -> Dict[str, int]:
    if class_map_path is None or not class_map_path.exists():
        return {
            "background": 0,
            "detached_fruit": 1,
            "ripe_fruit": 2,
            "unripe_fruit": 3,
            "small_green": 4,
            "large_green": 5,
            "calyx": 6,
            "flower": 7,
            "stem": 8,
            "bud": 9,
            "leaf": 10,
        }
    data = json.loads(class_map_path.read_text(encoding="utf-8"))
    raw = data.get("semantic_name_to_id", {})
    return {normalize_class_name(str(k)): int(v) for k, v in raw.items()}


def parse_int_list(text: Optional[str]) -> List[int]:
    if not text:
        return []
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def parse_name_list(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return [normalize_class_name(part) for part in text.split(",") if part.strip()]


def resolve_class_names_to_ids(class_names: Sequence[str], class_map: Dict[str, int]) -> Dict[str, int]:
    resolved: Dict[str, int] = {}
    missing = []
    for class_name in class_names:
        normalized = normalize_class_name(class_name)
        if normalized not in class_map:
            missing.append(class_name)
            continue
        resolved[normalized] = int(class_map[normalized])
    if missing:
        available = ", ".join(sorted(class_map.keys()))
        raise ValueError(f"Missing classes in class_map.json: {missing}. Available classes: {available}")
    return resolved


def compute_small_object_weight_hint(mask: np.ndarray, small_class_ids: Sequence[int]) -> float:
    if mask.size == 0 or not small_class_ids:
        return 1.0
    total_foreground = float(np.count_nonzero(mask > 0))
    if total_foreground == 0:
        return 1.0
    small_pixels = float(np.count_nonzero(np.isin(mask, small_class_ids)))
    return 1.0 + min(2.0, small_pixels / total_foreground)


def connected_component_boxes(binary_mask: np.ndarray, min_area: int) -> List[Tuple[Tuple[int, int, int, int], int]]:
    if binary_mask.size == 0 or np.count_nonzero(binary_mask) == 0:
        return []
    component_count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    boxes: List[Tuple[Tuple[int, int, int, int], int]] = []
    for component_id in range(1, component_count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[component_id, cv2.CC_STAT_LEFT])
        y = int(stats[component_id, cv2.CC_STAT_TOP])
        w = int(stats[component_id, cv2.CC_STAT_WIDTH])
        h = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        boxes.append(((x, y, x + w, y + h), area))
    return boxes


def padded_square_box(box: Tuple[int, int, int, int], image_width: int, image_height: int, padding_ratio: float) -> Tuple[int, int, int, int]:
    left, top, right, bottom = box
    width = max(1, right - left)
    height = max(1, bottom - top)
    side = max(width, height)
    side = int(math.ceil(side * (1.0 + max(0.0, padding_ratio) * 2.0)))
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    half = side / 2.0
    out_left = int(math.floor(cx - half))
    out_top = int(math.floor(cy - half))
    out_right = out_left + side
    out_bottom = out_top + side

    if out_left < 0:
        out_right -= out_left
        out_left = 0
    if out_top < 0:
        out_bottom -= out_top
        out_top = 0
    if out_right > image_width:
        shift = out_right - image_width
        out_left = max(0, out_left - shift)
        out_right = image_width
    if out_bottom > image_height:
        shift = out_bottom - image_height
        out_top = max(0, out_top - shift)
        out_bottom = image_height

    return (int(out_left), int(out_top), int(out_right), int(out_bottom))


class StrawberrySegDataset(Dataset):
    DEFAULT_FOCUS_CLASSES = [
        "ripe_fruit",
        "unripe_fruit",
        "small_green",
        "large_green",
        "detached_fruit",
        "flower",
    ]
    DEFAULT_FOCUS_OVERSAMPLE = {
        "flower": 1,
        "detached_fruit": 5,
        "ripe_fruit": 4,
        "unripe_fruit": 4,
        "small_green": 4,
        "large_green": 4,
    }
    DEFAULT_FOCUS_PRIORITY = {
        "detached_fruit": 6,
        "ripe_fruit": 5,
        "unripe_fruit": 4,
        "small_green": 4,
        "large_green": 4,
        "flower": 2,
    }
    DEFAULT_MAX_FOCUS_PER_CLASS = {
        "detached_fruit": 3,
        "ripe_fruit": 3,
        "unripe_fruit": 3,
        "small_green": 3,
        "large_green": 3,
        "flower": 2,
    }

    def __init__(
        self,
        image_dir: Path,
        mask_dir: Path,
        image_size: Optional[Tuple[int, int]] = None,
        mode: str = "full",
        tile_size: int = 512,
        tile_stride: int = 512,
        object_classes: Optional[Sequence[int]] = None,
        object_padding: int = 32,
        min_component_area: int = 25,
        limit_samples: Optional[int] = None,
        class_map_path: Optional[Path] = None,
        small_class_ids: Optional[Sequence[int]] = None,
        enable_focus_crops: bool = False,
        focus_class_names: Optional[Sequence[str]] = None,
        focus_prob: float = 0.5,
        focus_padding: float = 0.25,
        min_focus_area_px: int = 36,
        leaf_context_prob: float = 0.15,
        max_focus_crops_per_image: int = 6,
        seed: int = 13,
        augment: bool = False,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.0,
        brightness_jitter: float = 0.08,
        contrast_jitter: float = 0.08,
        saturation_jitter: float = 0.08,
        blur_prob: float = 0.0,
        use_bed_row_roi: bool = False,
        roi_margin_ratio: float = 0.12,
        detached_margin_ratio: float = 0.18,
        roi_min_foreground_px: int = 64,
        ignore_outside_roi: bool = False,
        corrections_json: Optional[Path] = None,
        ignore_index: int = 255,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.mode = mode
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.object_classes = list(object_classes or [])
        self.object_padding = object_padding
        self.min_component_area = min_component_area
        self.class_map = load_class_map(class_map_path)
        self.id_to_name = {int(v): k for k, v in self.class_map.items()}
        self.small_class_ids = list(small_class_ids or [])
        self.enable_focus_crops = enable_focus_crops
        self.focus_class_names = [normalize_class_name(x) for x in (focus_class_names or self.DEFAULT_FOCUS_CLASSES)]
        self.focus_class_ids = resolve_class_names_to_ids(self.focus_class_names, self.class_map) if self.enable_focus_crops or mode == "mixed_full_and_focus" else {}
        self.focus_prob = float(max(0.0, min(1.0, focus_prob)))
        self.focus_padding = max(0.0, focus_padding)
        self.min_focus_area_px = max(1, min_focus_area_px)
        self.leaf_context_prob = float(max(0.0, min(1.0, leaf_context_prob)))
        self.max_focus_crops_per_image = max(1, max_focus_crops_per_image)
        self.rng = np.random.default_rng(seed)
        self.augment = augment
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.brightness_jitter = brightness_jitter
        self.contrast_jitter = contrast_jitter
        self.saturation_jitter = saturation_jitter
        self.blur_prob = blur_prob
        self.use_bed_row_roi = use_bed_row_roi
        self.roi_margin_ratio = max(0.0, roi_margin_ratio)
        self.detached_margin_ratio = max(0.0, detached_margin_ratio)
        self.roi_min_foreground_px = max(1, roi_min_foreground_px)
        self.ignore_outside_roi = ignore_outside_roi
        self.corrections_json = corrections_json
        self.ignore_index = int(ignore_index)
        self.corrections_map = load_correction_map(corrections_json)
        self.sampling_summary: Dict[str, object] = {}
        self.samples = self._build_samples()
        if limit_samples is not None:
            self.samples = self.samples[:limit_samples]
            self._refresh_sampling_summary()

    def _build_samples(self) -> List[SampleSpec]:
        mask_paths = sorted(self.mask_dir.glob("*.png"))
        samples: List[SampleSpec] = []
        for mask_path in mask_paths:
            image_path = self.image_dir / f"{mask_path.stem}.jpg"
            if not image_path.exists():
                image_path = self.image_dir / f"{mask_path.stem}.png"
            if not image_path.exists():
                continue
            if self.mode in ("full", "full_frame"):
                samples.append(SampleSpec(image_path=image_path, mask_path=mask_path, sample_kind="full_frame", source_image_id=mask_path.stem))
            elif self.mode == "tiles":
                samples.extend(self._tile_samples(image_path, mask_path))
            elif self.mode == "objects":
                samples.extend(self._object_samples(image_path, mask_path))
            elif self.mode == "mixed_full_and_focus":
                samples.extend(self._mixed_samples(image_path, mask_path))
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")
        self.samples = samples
        self._refresh_sampling_summary()
        return samples

    def _refresh_sampling_summary(self) -> None:
        kind_counts = Counter(sample.sample_kind for sample in self.samples)
        focus_counts = Counter(sample.object_class_name for sample in self.samples if sample.sample_kind in ("fruit_focus_crop", "flower_focus_crop", "leaf_context_crop") and sample.object_class_name)
        self.sampling_summary = {
            "sample_count": len(self.samples),
            "sample_kind_counts": dict(kind_counts),
            "focus_crop_counts_by_class": dict(focus_counts),
            "correction_image_count": len(self.corrections_map),
        }

    def _tile_samples(self, image_path: Path, mask_path: Path) -> List[SampleSpec]:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return []
        height, width = mask.shape[:2]
        samples: List[SampleSpec] = []
        max_top = max(1, height - self.tile_size + 1)
        max_left = max(1, width - self.tile_size + 1)
        for top in range(0, max_top, self.tile_stride):
            for left in range(0, max_left, self.tile_stride):
                bottom = min(height, top + self.tile_size)
                right = min(width, left + self.tile_size)
                tile = mask[top:bottom, left:right]
                if np.count_nonzero(tile) == 0:
                    continue
                samples.append(SampleSpec(image_path=image_path, mask_path=mask_path, sample_kind="tile", crop_box=(left, top, right, bottom), source_image_id=mask_path.stem))
        if not samples:
            samples.append(SampleSpec(image_path=image_path, mask_path=mask_path, sample_kind="full_frame", source_image_id=mask_path.stem))
        return samples

    def _object_samples(self, image_path: Path, mask_path: Path) -> List[SampleSpec]:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return []
        height, width = mask.shape[:2]
        samples: List[SampleSpec] = []
        target_classes = self.object_classes or [idx for idx in sorted(set(self.class_map.values())) if idx > 0]
        for class_id in target_classes:
            for box, area in connected_component_boxes(mask == class_id, self.min_component_area):
                left, top, right, bottom = padded_square_box(box, width, height, self.object_padding / max(1.0, max(right - left, bottom - top)))
                samples.append(SampleSpec(
                    image_path=image_path,
                    mask_path=mask_path,
                    sample_kind="object",
                    crop_box=(left, top, right, bottom),
                    object_class_id=class_id,
                    object_class_name=self.id_to_name.get(class_id),
                    component_area=area,
                    source_image_id=mask_path.stem,
                ))
        if not samples:
            samples.append(SampleSpec(image_path=image_path, mask_path=mask_path, sample_kind="full_frame", source_image_id=mask_path.stem))
        return samples

    def _mixed_samples(self, image_path: Path, mask_path: Path) -> List[SampleSpec]:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return []
        height, width = mask.shape[:2]
        samples: List[SampleSpec] = [SampleSpec(image_path=image_path, mask_path=mask_path, sample_kind="full_frame", source_image_id=mask_path.stem)]
        if not self.enable_focus_crops:
            return samples

        focus_candidates_by_class: Dict[str, List[SampleSpec]] = {}
        focus_added = 0
        for class_name, class_id in self.focus_class_ids.items():
            boxes = connected_component_boxes(mask == class_id, self.min_focus_area_px)
            for box, area in boxes:
                if self.rng.random() > self.focus_prob:
                    continue
                crop_box = padded_square_box(box, width, height, self.focus_padding)
                left, top, right, bottom = crop_box
                if right - left < 4 or bottom - top < 4:
                    continue
                sample_kind = "flower_focus_crop" if class_name == "flower" else "fruit_focus_crop"
                focus_candidates_by_class.setdefault(class_name, []).append(SampleSpec(
                    image_path=image_path,
                    mask_path=mask_path,
                    sample_kind=sample_kind,
                    crop_box=crop_box,
                    object_class_id=class_id,
                    object_class_name=class_name,
                    component_area=area,
                    source_image_id=mask_path.stem,
                ))

        focus_candidates: List[SampleSpec] = []
        for class_name, class_candidates in focus_candidates_by_class.items():
            class_candidates.sort(key=lambda sample: sample.component_area or 0, reverse=True)
            focus_candidates.extend(class_candidates[: self.DEFAULT_MAX_FOCUS_PER_CLASS.get(class_name, 2)])

        focus_candidates.sort(
            key=lambda sample: (
                self.DEFAULT_FOCUS_PRIORITY.get(sample.object_class_name or "", 1),
                self.DEFAULT_FOCUS_OVERSAMPLE.get(sample.object_class_name or "", 1),
                sample.component_area or 0,
            ),
            reverse=True,
        )
        for candidate in focus_candidates:
            repeats = self.DEFAULT_FOCUS_OVERSAMPLE.get(candidate.object_class_name or "", 1)
            samples.extend([candidate] * repeats)
            focus_added += 1
            if focus_added >= self.max_focus_crops_per_image:
                break

        if self.leaf_context_prob > 0.0 and "leaf" in self.class_map:
            leaf_boxes = connected_component_boxes(mask == self.class_map["leaf"], max(self.min_component_area, self.min_focus_area_px * 2))
            leaf_added = 0
            for box, area in leaf_boxes:
                if self.rng.random() > self.leaf_context_prob:
                    continue
                crop_box = padded_square_box(box, width, height, max(self.focus_padding, 0.35))
                samples.append(SampleSpec(
                    image_path=image_path,
                    mask_path=mask_path,
                    sample_kind="leaf_context_crop",
                    crop_box=crop_box,
                    object_class_id=self.class_map["leaf"],
                    object_class_name="leaf",
                    component_area=area,
                    source_image_id=mask_path.stem,
                ))
                leaf_added += 1
                if leaf_added >= 2:
                    break

        return samples

    def _apply_augmentations(self, image_np: np.ndarray, mask_np: np.ndarray, roi_mask_np: Optional[np.ndarray], sample: SampleSpec) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        if not self.augment:
            return image_np, mask_np, roi_mask_np
        if self.horizontal_flip_prob > 0 and self.rng.random() < self.horizontal_flip_prob:
            image_np = np.ascontiguousarray(np.fliplr(image_np))
            mask_np = np.ascontiguousarray(np.fliplr(mask_np))
            if roi_mask_np is not None:
                roi_mask_np = np.ascontiguousarray(np.fliplr(roi_mask_np))
        if self.vertical_flip_prob > 0 and self.rng.random() < self.vertical_flip_prob:
            image_np = np.ascontiguousarray(np.flipud(image_np))
            mask_np = np.ascontiguousarray(np.flipud(mask_np))
            if roi_mask_np is not None:
                roi_mask_np = np.ascontiguousarray(np.flipud(roi_mask_np))

        image_f = image_np.astype(np.float32)
        if self.brightness_jitter > 0:
            image_f += self.rng.uniform(-self.brightness_jitter, self.brightness_jitter) * 255.0
        if self.contrast_jitter > 0:
            contrast = 1.0 + self.rng.uniform(-self.contrast_jitter, self.contrast_jitter)
            image_f = (image_f - 127.5) * contrast + 127.5
        image_f = np.clip(image_f, 0.0, 255.0)
        image_np = image_f.astype(np.uint8)

        if self.saturation_jitter > 0:
            hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] *= 1.0 + self.rng.uniform(-self.saturation_jitter, self.saturation_jitter)
            hsv[..., 1] = np.clip(hsv[..., 1], 0.0, 255.0)
            image_np = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        if self.blur_prob > 0 and self.rng.random() < self.blur_prob:
            image_np = cv2.GaussianBlur(image_np, (3, 3), 0)
        return image_np, mask_np, roi_mask_np

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_np_full = np.array(Image.open(sample.image_path).convert("RGB"))
        mask_np_full = np.array(Image.open(sample.mask_path), dtype=np.uint8)
        roi_mask_full: Optional[np.ndarray] = None
        correction_meta = {
            "correction_applied": False,
            "bed_row_roi_mode": "disabled",
            "include_region_count": 0,
            "ignore_region_count": 0,
            "class_override_count": 0,
        }
        correction = self.corrections_map.get(sample.source_image_id or sample.mask_path.stem)
        if self.use_bed_row_roi or self.ignore_outside_roi or correction is not None:
            roi_mask_full = estimate_bed_row_roi_mask(
                image_rgb=image_np_full,
                semantic_mask=mask_np_full,
                roi_margin_ratio=self.roi_margin_ratio,
                detached_margin_ratio=self.detached_margin_ratio,
                min_foreground_px=self.roi_min_foreground_px,
                detached_class_id=self.class_map.get("detached_fruit"),
            )
            roi_mask_full, correction_meta = apply_roi_corrections(roi_mask_full, correction)

        image_np = image_np_full
        mask_np = mask_np_full
        roi_mask_np = roi_mask_full

        if sample.crop_box is not None:
            left, top, right, bottom = sample.crop_box
            image_np = image_np[top:bottom, left:right]
            mask_np = mask_np[top:bottom, left:right]
            if roi_mask_np is not None:
                roi_mask_np = roi_mask_np[top:bottom, left:right]

        image_np, mask_np, roi_mask_np = self._apply_augmentations(image_np, mask_np, roi_mask_np, sample)

        if self.ignore_outside_roi and roi_mask_np is not None:
            mask_np = np.where(roi_mask_np, mask_np, self.ignore_index).astype(np.uint8)

        if self.image_size is not None:
            width, height = self.image_size
            image_np = cv2.resize(image_np, (width, height), interpolation=cv2.INTER_LINEAR)
            mask_np = cv2.resize(mask_np, (width, height), interpolation=cv2.INTER_NEAREST)
            if roi_mask_np is not None:
                roi_mask_np = cv2.resize(roi_mask_np.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0

        image_tensor = torch.from_numpy(image_np.astype(np.float32) / 255.0).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_np.astype(np.int64))
        valid_mask_np = mask_np[mask_np != self.ignore_index]
        unique_classes = np.unique(valid_mask_np).tolist() if valid_mask_np.size else []
        metadata = {
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path),
            "sample_kind": sample.sample_kind,
            "crop_box": sample.crop_box,
            "object_class_id": sample.object_class_id,
            "object_class_name": sample.object_class_name,
            "component_area": sample.component_area,
            "source_image_id": sample.source_image_id,
            "small_object_weight_hint": compute_small_object_weight_hint(np.where(mask_np == self.ignore_index, 0, mask_np), self.small_class_ids),
            "present_class_ids": unique_classes,
            "roi_applied": roi_mask_np is not None,
            "roi_coverage_fraction": float(np.mean(roi_mask_np.astype(np.float32))) if roi_mask_np is not None else 1.0,
            "ignored_fraction": float(np.mean(mask_np == self.ignore_index)),
            "correction_applied": bool(correction_meta.get("correction_applied", False)),
            "bed_row_roi_mode": correction_meta.get("bed_row_roi_mode", "disabled"),
            "include_region_count": int(correction_meta.get("include_region_count", 0)),
            "ignore_region_count": int(correction_meta.get("ignore_region_count", 0)),
            "class_override_count": int(correction_meta.get("class_override_count", 0)),
        }
        return image_tensor, mask_tensor, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--class-map", type=Path, default=None)
    parser.add_argument("--mode", choices=["full", "full_frame", "tiles", "objects", "mixed_full_and_focus"], default="full")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-stride", type=int, default=512)
    parser.add_argument("--object-classes", type=str, default="")
    parser.add_argument("--object-padding", type=int, default=32)
    parser.add_argument("--min-component-area", type=int, default=25)
    parser.add_argument("--resize-width", type=int, default=512)
    parser.add_argument("--resize-height", type=int, default=512)
    parser.add_argument("--small-class-ids", type=str, default="1,2,3,4,6,7,8,9")
    parser.add_argument("--limit-samples", type=int, default=5)
    parser.add_argument("--enable-focus-crops", action="store_true")
    parser.add_argument("--focus-classes", type=str, default="ripe fruit,unripe fruit,small green,large green,detached fruit,flower")
    parser.add_argument("--focus-prob", type=float, default=0.5)
    parser.add_argument("--focus-padding", type=float, default=0.25)
    parser.add_argument("--min-focus-area-px", type=int, default=36)
    parser.add_argument("--leaf-context-prob", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--use-bed-row-roi", action="store_true")
    parser.add_argument("--roi-margin-ratio", type=float, default=0.12)
    parser.add_argument("--detached-margin-ratio", type=float, default=0.18)
    parser.add_argument("--roi-min-foreground-px", type=int, default=64)
    parser.add_argument("--ignore-outside-roi", action="store_true")
    parser.add_argument("--corrections-json", type=Path, default=None)
    parser.add_argument("--ignore-index", type=int, default=255)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = StrawberrySegDataset(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        image_size=(args.resize_width, args.resize_height),
        mode=args.mode,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        object_classes=parse_int_list(args.object_classes),
        object_padding=args.object_padding,
        min_component_area=args.min_component_area,
        limit_samples=args.limit_samples,
        class_map_path=args.class_map,
        small_class_ids=parse_int_list(args.small_class_ids),
        enable_focus_crops=args.enable_focus_crops,
        focus_class_names=parse_name_list(args.focus_classes),
        focus_prob=args.focus_prob,
        focus_padding=args.focus_padding,
        min_focus_area_px=args.min_focus_area_px,
        leaf_context_prob=args.leaf_context_prob,
        seed=args.seed,
        augment=args.augment,
        use_bed_row_roi=args.use_bed_row_roi,
        roi_margin_ratio=args.roi_margin_ratio,
        detached_margin_ratio=args.detached_margin_ratio,
        roi_min_foreground_px=args.roi_min_foreground_px,
        ignore_outside_roi=args.ignore_outside_roi,
        corrections_json=args.corrections_json,
        ignore_index=args.ignore_index,
    )
    print(json.dumps(dataset.sampling_summary, indent=2, default=str))
    print(f"Dataset samples: {len(dataset)}")
    for idx in range(min(len(dataset), args.limit_samples)):
        image_tensor, mask_tensor, metadata = dataset[idx]
        unique_classes = np.unique(mask_tensor.numpy()).tolist()
        print(json.dumps({
            "index": idx,
            "image_shape": list(image_tensor.shape),
            "mask_shape": list(mask_tensor.shape),
            "unique_classes": unique_classes,
            "metadata": metadata,
        }, indent=2, default=str))


if __name__ == "__main__":
    main()
