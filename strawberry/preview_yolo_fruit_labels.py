#!/usr/bin/env python3
"""
Preview YOLO fruit labels by drawing boxes over source images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-yaml", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--line-thickness", type=int, default=2)
    return parser


def load_dataset_yaml(path: Path) -> Dict[str, object]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid dataset yaml: {path}")
    return data


def class_colors() -> List[Tuple[int, int, int]]:
    return [
        (255, 40, 40),
        (255, 170, 60),
        (150, 240, 100),
        (70, 190, 70),
        (200, 60, 220),
        (255, 255, 255),
    ]


def resolve_dirs(dataset_yaml: Path, split_path: str) -> Tuple[Path, Path]:
    data = load_dataset_yaml(dataset_yaml)
    root = Path(str(data.get("path", dataset_yaml.parent))).resolve()
    image_dir = root / split_path
    label_dir = root / split_path.replace("images", "labels")
    return image_dir, label_dir


def draw_labels(image, label_path: Path, class_names: Dict[int, str], thickness: int):
    height, width = image.shape[:2]
    colors = class_colors()
    if not label_path.exists():
        return image, 0
    count = 0
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        cx, cy, bw, bh = [float(value) for value in parts[1:]]
        box_w = bw * width
        box_h = bh * height
        left = int(round(cx * width - box_w / 2.0))
        top = int(round(cy * height - box_h / 2.0))
        right = int(round(cx * width + box_w / 2.0))
        bottom = int(round(cy * height + box_h / 2.0))
        color = colors[class_id % len(colors)]
        cv2.rectangle(image, (left, top), (right, bottom), color, thickness)
        label = class_names.get(class_id, str(class_id))
        cv2.putText(image, label, (left, max(18, top - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        count += 1
    return image, count


def main() -> None:
    args = build_parser().parse_args()
    data = load_dataset_yaml(args.dataset_yaml)
    split_path = str(data[args.split])
    raw_names = data.get("names", {})
    class_names = {int(key): str(value) for key, value in raw_names.items()} if isinstance(raw_names, dict) else {i: str(v) for i, v in enumerate(raw_names)}
    image_dir, label_dir = resolve_dirs(args.dataset_yaml, split_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])[: args.limit]
    preview_paths: List[str] = []
    total_boxes = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        preview, box_count = draw_labels(image, label_path, class_names, args.line_thickness)
        preview_path = args.output_dir / image_path.name
        cv2.imwrite(str(preview_path), preview)
        preview_paths.append(str(preview_path))
        total_boxes += box_count

    summary = {
        "dataset_yaml": str(args.dataset_yaml),
        "split": args.split,
        "preview_count": len(preview_paths),
        "total_boxes_drawn": total_boxes,
        "preview_paths": preview_paths[: min(8, len(preview_paths))],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
