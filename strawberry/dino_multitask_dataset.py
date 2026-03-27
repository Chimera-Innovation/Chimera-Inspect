#!/usr/bin/env python3
"""
Dataset scaffold for multitask DINO loading across fruit/flower refinement and leaf-stress ROIs.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

DEFAULT_TASK_CROP_FIELDS = {
    "fruit_flower_refinement": "tight_crop_path",
    "leaf_stress": "context_crop_path",
}


@dataclass
class MultiTaskRecord:
    roi_id: str
    task_type: str
    source_branch: str
    split: str
    image_path: Optional[Path]
    tight_crop_path: Path
    context_crop_path: Path
    mask_path: Optional[Path]
    class_label: str
    bbox: Dict[str, int]
    area: Optional[float]
    morphology_features: Dict[str, object]
    metadata_json: Dict[str, object]
    raw: Dict[str, object]


def load_manifest_rows(manifest_path: Path) -> List[Dict[str, object]]:
    suffix = manifest_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected list in {manifest_path}")
        return [dict(row) for row in data]
    if suffix == ".jsonl":
        rows: List[Dict[str, object]] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def optional_path(value: object) -> Optional[Path]:
    text = str(value or "").strip()
    return Path(text) if text else None


def parse_bbox(row: Dict[str, object]) -> Dict[str, int]:
    if row.get("bbox"):
        bbox = row["bbox"]
        if isinstance(bbox, str):
            bbox = json.loads(bbox)
        return {k: int(v) for k, v in dict(bbox).items()}
    return {
        "left": int(float(row.get("bbox_left", 0) or 0)),
        "top": int(float(row.get("bbox_top", 0) or 0)),
        "right": int(float(row.get("bbox_right", 0) or 0)),
        "bottom": int(float(row.get("bbox_bottom", 0) or 0)),
    }


def parse_json_field(value: object) -> Dict[str, object]:
    if value in (None, ""):
        return {}
    if isinstance(value, dict):
        return dict(value)
    return json.loads(str(value))


class DinoMultitaskDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        image_size: int = 224,
        split: Optional[str] = None,
        task_types: Optional[Sequence[str]] = None,
        task_crop_fields: Optional[Dict[str, str]] = None,
        augment: bool = False,
        max_samples: Optional[int] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.task_types = set(task_types or [])
        self.task_crop_fields = {**DEFAULT_TASK_CROP_FIELDS, **(task_crop_fields or {})}
        self.records: List[MultiTaskRecord] = []
        self.task_to_label_index: Dict[str, Dict[str, int]] = {}
        self.filter_summary = {
            "input_rows": 0,
            "kept_rows": 0,
            "skipped_split": 0,
            "skipped_task": 0,
            "skipped_missing_crop": 0,
        }

        rows = load_manifest_rows(self.manifest_path)
        self.filter_summary["input_rows"] = len(rows)
        grouped_labels: Dict[str, List[str]] = defaultdict(list)

        for row in rows:
            row_split = str(row.get("split") or "").strip() or "train"
            task_type = str(row.get("task_type") or "").strip()
            if self.split and row_split != self.split:
                self.filter_summary["skipped_split"] += 1
                continue
            if self.task_types and task_type not in self.task_types:
                self.filter_summary["skipped_task"] += 1
                continue

            tight_crop_path = optional_path(row.get("tight_crop_path"))
            context_crop_path = optional_path(row.get("context_crop_path"))
            if tight_crop_path is None or context_crop_path is None:
                self.filter_summary["skipped_missing_crop"] += 1
                continue
            crop_field = self.task_crop_fields.get(task_type, "context_crop_path")
            selected_crop = optional_path(row.get(crop_field))
            if selected_crop is None or not selected_crop.exists():
                self.filter_summary["skipped_missing_crop"] += 1
                continue

            class_label = str(row.get("class_label") or "").strip()
            if class_label:
                grouped_labels[task_type].append(class_label)

            record = MultiTaskRecord(
                roi_id=str(row.get("roi_id") or ""),
                task_type=task_type,
                source_branch=str(row.get("source_branch") or ""),
                split=row_split,
                image_path=optional_path(row.get("image_path")),
                tight_crop_path=tight_crop_path,
                context_crop_path=context_crop_path,
                mask_path=optional_path(row.get("mask_path")),
                class_label=class_label,
                bbox=parse_bbox(row),
                area=float(row.get("area")) if row.get("area") not in (None, "") else None,
                morphology_features=parse_json_field(row.get("morphology_features")),
                metadata_json=parse_json_field(row.get("metadata_json")),
                raw=dict(row),
            )
            self.records.append(record)
            self.filter_summary["kept_rows"] += 1
            if max_samples is not None and len(self.records) >= max_samples:
                break

        self.task_to_label_index = {
            task_type: {label: idx for idx, label in enumerate(sorted(set(labels)))}
            for task_type, labels in grouped_labels.items()
        }

        transform_steps: List[object] = []
        if augment:
            transform_steps.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.02),
            ])
        transform_steps.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        self.transform = transforms.Compose(transform_steps)

    def __len__(self) -> int:
        return len(self.records)

    def _selected_crop_path(self, record: MultiTaskRecord) -> Path:
        crop_field = self.task_crop_fields.get(record.task_type, "context_crop_path")
        if crop_field == "tight_crop_path":
            return record.tight_crop_path
        if crop_field == "context_crop_path":
            return record.context_crop_path
        custom = optional_path(record.raw.get(crop_field))
        return custom if custom is not None else record.context_crop_path

    def __getitem__(self, index: int):
        record = self.records[index]
        crop_path = self._selected_crop_path(record)
        image = Image.open(crop_path).convert("RGB")
        tensor = self.transform(image)
        task_labels = self.task_to_label_index.get(record.task_type, {})
        label_index = task_labels.get(record.class_label, -1)
        metadata = {
            "roi_id": record.roi_id,
            "task_type": record.task_type,
            "source_branch": record.source_branch,
            "split": record.split,
            "class_label": record.class_label,
            "crop_path": str(crop_path),
            "tight_crop_path": str(record.tight_crop_path),
            "context_crop_path": str(record.context_crop_path),
            "mask_path": str(record.mask_path) if record.mask_path else "",
            "bbox": record.bbox,
            "area": record.area,
            "morphology_features": record.morphology_features,
            "metadata_json": record.metadata_json,
        }
        return tensor, record.task_type, label_index, metadata

    def task_counts(self) -> Dict[str, int]:
        return dict(sorted(Counter(record.task_type for record in self.records).items()))

    def task_label_counts(self) -> Dict[str, Dict[str, int]]:
        counts: Dict[str, Counter[str]] = defaultdict(Counter)
        for record in self.records:
            label = record.class_label or "_unlabeled"
            counts[record.task_type][label] += 1
        return {task: dict(sorted(counter.items())) for task, counter in sorted(counts.items())}


def multitask_collate(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    task_types = [item[1] for item in batch]
    labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
    metadata = [item[3] for item in batch]
    return images, task_types, labels, metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--split", default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--limit-samples", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = DinoMultitaskDataset(
        manifest_path=args.manifest,
        split=args.split,
        image_size=args.image_size,
        augment=False,
        max_samples=args.max_samples,
    )
    print(json.dumps({
        "sample_count": len(dataset),
        "task_counts": dataset.task_counts(),
        "task_label_counts": dataset.task_label_counts(),
        "task_to_label_index": dataset.task_to_label_index,
        "filter_summary": dataset.filter_summary,
    }, indent=2))
    for index in range(min(args.limit_samples, len(dataset))):
        tensor, task_type, label_index, metadata = dataset[index]
        print(json.dumps({
            "index": index,
            "tensor_shape": list(tensor.shape),
            "task_type": task_type,
            "label_index": int(label_index),
            "metadata": metadata,
        }, indent=2))


if __name__ == "__main__":
    main()
