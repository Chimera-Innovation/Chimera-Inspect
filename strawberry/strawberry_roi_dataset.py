#!/usr/bin/env python3
"""
Dataset loader for strawberry fruit ROI classification.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

DEFAULT_ROI_CLASS_NAMES = [
    "ripe_fruit",
    "unripe_fruit",
    "small_green",
    "large_green",
    "detached_fruit",
    "flower",
]


@dataclass
class RoiRecord:
    roi_id: str
    image_id: str
    class_name: str
    class_id: int
    crop_path: Path
    tight_crop_path: Path
    bbox: Tuple[int, int, int, int]
    area: int
    raw: Dict[str, object]


def normalize_class_name(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def load_roi_manifest(manifest_path: Path) -> List[Dict[str, object]]:
    if manifest_path.suffix.lower() == ".json":
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: List[Dict[str, object]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))
    return rows


def build_class_index(class_names: Sequence[str]) -> Dict[str, int]:
    return {normalize_class_name(name): idx for idx, name in enumerate(class_names)}


def safe_int(row: Dict[str, object], key: str, default: int = 0) -> int:
    value = row.get(key, default)
    if value in (None, ""):
        return default
    return int(float(value))


def resolve_source_size(source_path: Path, cache: Dict[Path, Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if not source_path:
        return None
    if source_path in cache:
        return cache[source_path]
    if not source_path.exists():
        return None
    with Image.open(source_path) as image:
        size = image.size
    cache[source_path] = size
    return size


class StrawberryRoiDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        image_size: int = 224,
        crop_field: str = "context_crop_path",
        class_names: Sequence[str] = DEFAULT_ROI_CLASS_NAMES,
        augment: bool = False,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.0,
        color_jitter: float = 0.1,
        min_area: int = 0,
        max_bbox_coverage: float = 1.0,
        max_context_coverage: float = 1.0,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.crop_field = crop_field
        self.class_names = [normalize_class_name(name) for name in class_names]
        self.class_to_index = build_class_index(self.class_names)
        self.records: List[RoiRecord] = []
        self.filter_summary = {
            "input_rows": 0,
            "kept_rows": 0,
            "skipped_missing_crop": 0,
            "skipped_unknown_class": 0,
            "skipped_min_area": 0,
            "skipped_bbox_coverage": 0,
            "skipped_context_coverage": 0,
        }

        source_size_cache: Dict[Path, Tuple[int, int]] = {}
        rows = load_roi_manifest(self.manifest_path)
        self.filter_summary["input_rows"] = len(rows)
        for row in rows:
            class_name = normalize_class_name(str(row["class_name"]))
            if class_name not in self.class_to_index:
                self.filter_summary["skipped_unknown_class"] += 1
                continue
            crop_path = Path(str(row.get(crop_field, "")))
            tight_crop_path = Path(str(row.get("tight_crop_path", crop_path)))
            if not crop_path.exists():
                self.filter_summary["skipped_missing_crop"] += 1
                continue

            area = safe_int(row, "area")
            if area < min_area:
                self.filter_summary["skipped_min_area"] += 1
                continue

            source_image_path = Path(str(row.get("source_image_path", ""))) if row.get("source_image_path") else None
            source_size = resolve_source_size(source_image_path, source_size_cache) if source_image_path else None
            if source_size is not None:
                source_w, source_h = source_size
                source_area = max(1, source_w * source_h)
                bbox_w = safe_int(row, "bbox_width", safe_int(row, "bbox_right") - safe_int(row, "bbox_left"))
                bbox_h = safe_int(row, "bbox_height", safe_int(row, "bbox_bottom") - safe_int(row, "bbox_top"))
                bbox_coverage = (bbox_w * bbox_h) / source_area
                context_w = safe_int(row, "context_right") - safe_int(row, "context_left")
                context_h = safe_int(row, "context_bottom") - safe_int(row, "context_top")
                context_coverage = (max(1, context_w) * max(1, context_h)) / source_area
                row["bbox_coverage"] = bbox_coverage
                row["context_coverage"] = context_coverage
                if bbox_coverage > max_bbox_coverage:
                    self.filter_summary["skipped_bbox_coverage"] += 1
                    continue
                if context_coverage > max_context_coverage:
                    self.filter_summary["skipped_context_coverage"] += 1
                    continue

            self.records.append(RoiRecord(
                roi_id=str(row["roi_id"]),
                image_id=str(row["image_id"]),
                class_name=class_name,
                class_id=int(row["class_id"]),
                crop_path=crop_path,
                tight_crop_path=tight_crop_path,
                bbox=(
                    safe_int(row, "bbox_left"),
                    safe_int(row, "bbox_top"),
                    safe_int(row, "bbox_right"),
                    safe_int(row, "bbox_bottom"),
                ),
                area=area,
                raw=row,
            ))
            self.filter_summary["kept_rows"] += 1

        transform_steps: List[object] = []
        if augment:
            transform_steps.append(transforms.RandomHorizontalFlip(p=horizontal_flip_prob))
            if vertical_flip_prob > 0.0:
                transform_steps.append(transforms.RandomVerticalFlip(p=vertical_flip_prob))
            if color_jitter > 0.0:
                transform_steps.append(transforms.ColorJitter(
                    brightness=color_jitter,
                    contrast=color_jitter,
                    saturation=color_jitter,
                    hue=min(0.02, color_jitter / 5.0),
                ))
        transform_steps.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        self.transform = transforms.Compose(transform_steps)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.crop_path).convert("RGB")
        tensor = self.transform(image)
        label = self.class_to_index[record.class_name]
        metadata = {
            "roi_id": record.roi_id,
            "image_id": record.image_id,
            "class_name": record.class_name,
            "class_id": record.class_id,
            "crop_path": str(record.crop_path),
            "tight_crop_path": str(record.tight_crop_path),
            "bbox": record.bbox,
            "area": record.area,
            "bbox_coverage": record.raw.get("bbox_coverage"),
            "context_coverage": record.raw.get("context_coverage"),
        }
        return tensor, label, metadata

    def class_counts(self) -> Dict[str, int]:
        counter = Counter(record.class_name for record in self.records)
        return dict(sorted(counter.items()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-manifest", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--crop-field", default="context_crop_path")
    parser.add_argument("--limit-samples", type=int, default=3)
    parser.add_argument("--min-area", type=int, default=0)
    parser.add_argument("--max-bbox-coverage", type=float, default=1.0)
    parser.add_argument("--max-context-coverage", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = StrawberryRoiDataset(
        manifest_path=args.roi_manifest,
        image_size=args.image_size,
        crop_field=args.crop_field,
        augment=False,
        min_area=args.min_area,
        max_bbox_coverage=args.max_bbox_coverage,
        max_context_coverage=args.max_context_coverage,
    )
    print(json.dumps({
        "sample_count": len(dataset),
        "class_counts": dataset.class_counts(),
        "class_names": dataset.class_names,
        "filter_summary": dataset.filter_summary,
    }, indent=2))
    for index in range(min(args.limit_samples, len(dataset))):
        tensor, label, metadata = dataset[index]
        print(json.dumps({
            "index": index,
            "tensor_shape": list(tensor.shape),
            "label_index": int(label),
            "metadata": metadata,
        }, indent=2))


if __name__ == "__main__":
    main()
