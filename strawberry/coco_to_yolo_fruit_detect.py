#!/usr/bin/env python3
"""
Convert strawberry COCO annotations into a YOLO fruit/flower detection dataset.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from pycocotools import mask as mask_utils  # type: ignore
except Exception:
    mask_utils = None

TARGET_CLASSES = [
    "ripe_fruit",
    "unripe_fruit",
    "small_green",
    "large_green",
    "detached_fruit",
    "flower",
]


def normalize_class_name(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-json", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--class-map-json", type=Path, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--overwrite-labels", action="store_true")
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument("--symlink-images", action="store_true")
    parser.add_argument("--report-name", default="fruit_yolo_conversion_report")
    return parser


def load_mapping(path: Path) -> Tuple[Dict[int, int], Dict[int, str], List[str]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    class_names = [str(name) for name in data["yolo_class_names"]]
    coco_map: Dict[int, int] = {}
    coco_names: Dict[int, str] = {}
    for key, value in data["coco_category_id_to_yolo"].items():
        category_id = int(key)
        coco_map[category_id] = int(value["yolo_id"])
        coco_names[category_id] = str(value["normalized_name"])
    return coco_map, coco_names, class_names


def resolve_image_path(image_dir: Path, file_name: str) -> Optional[Path]:
    candidate = image_dir / file_name
    if candidate.exists():
        return candidate
    candidate = image_dir / Path(file_name).name
    if candidate.exists():
        return candidate
    return None


def annotation_bbox(annotation: Dict[str, object]) -> Optional[Tuple[float, float, float, float]]:
    bbox = annotation.get("bbox")
    if isinstance(bbox, Sequence) and len(bbox) == 4:
        x, y, w, h = [float(value) for value in bbox]
        if w > 0 and h > 0:
            return (x, y, w, h)

    segmentation = annotation.get("segmentation")
    if isinstance(segmentation, list) and segmentation:
        xs: List[float] = []
        ys: List[float] = []
        for polygon in segmentation:
            if not isinstance(polygon, Sequence):
                continue
            coords = list(polygon)
            xs.extend(float(v) for v in coords[0::2])
            ys.extend(float(v) for v in coords[1::2])
        if xs and ys:
            min_x = min(xs)
            max_x = max(xs)
            min_y = min(ys)
            max_y = max(ys)
            return (min_x, min_y, max_x - min_x, max_y - min_y)

    if isinstance(segmentation, dict) and mask_utils is not None:
        try:
            decoded = mask_utils.decode(segmentation)
            ys, xs = decoded.nonzero()
            if len(xs) > 0 and len(ys) > 0:
                min_x = float(xs.min())
                max_x = float(xs.max())
                min_y = float(ys.min())
                max_y = float(ys.max())
                return (min_x, min_y, max_x - min_x + 1.0, max_y - min_y + 1.0)
        except Exception:
            return None
    return None


def clip_bbox(x: float, y: float, w: float, h: float, image_width: int, image_height: int) -> Optional[Tuple[float, float, float, float]]:
    left = max(0.0, x)
    top = max(0.0, y)
    right = min(float(image_width), x + w)
    bottom = min(float(image_height), y + h)
    clipped_w = right - left
    clipped_h = bottom - top
    if clipped_w <= 0 or clipped_h <= 0:
        return None
    return (left, top, clipped_w, clipped_h)


def yolo_line(class_id: int, bbox: Tuple[float, float, float, float], image_width: int, image_height: int) -> str:
    x, y, w, h = bbox
    cx = (x + w / 2.0) / float(image_width)
    cy = (y + h / 2.0) / float(image_height)
    nw = w / float(image_width)
    nh = h / float(image_height)
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def write_text(path: Path, lines: Sequence[str], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        existing = path.read_text(encoding="utf-8").splitlines()
        if existing == list(lines):
            return
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def prepare_image_destination(src: Path, dst: Path, copy_images: bool, symlink_images: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if symlink_images:
        dst.symlink_to(src)
    elif copy_images:
        shutil.copy2(src, dst)


def choose_split(image_ids: Sequence[int], val_fraction: float, seed: int) -> Dict[int, str]:
    image_ids = list(image_ids)
    rng = random.Random(seed)
    rng.shuffle(image_ids)
    val_count = int(round(len(image_ids) * val_fraction))
    val_ids = set(image_ids[:val_count])
    return {image_id: ("val" if image_id in val_ids else "train") for image_id in image_ids}


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    class_map_path = args.class_map_json or Path(__file__).with_name("fruit_yolo_class_map.json")
    coco_map, coco_names, class_names = load_mapping(class_map_path)
    print(json.dumps({
        "yolo_class_names": class_names,
        "coco_category_id_to_yolo": {str(k): coco_map[k] for k in sorted(coco_map.keys())},
        "coco_category_id_to_name": {str(k): coco_names[k] for k in sorted(coco_names.keys())},
    }, indent=2))

    coco = json.loads(args.coco_json.read_text(encoding="utf-8"))
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    category_lookup = {int(category["id"]): str(category["name"]) for category in categories}
    image_lookup = {int(image["id"]): image for image in images}
    image_ids = sorted(image_lookup.keys())
    if args.limit_images is not None:
        image_ids = image_ids[: args.limit_images]
    selected_ids = set(image_ids)
    split_by_image = choose_split(image_ids, args.val_fraction, args.seed)

    labels_by_image: Dict[int, List[str]] = defaultdict(list)
    class_counts: Counter[str] = Counter()
    skipped_classes: Counter[str] = Counter()
    skipped_annotations = 0
    sample_lines: List[str] = []

    for annotation in annotations:
        image_id = int(annotation["image_id"])
        if image_id not in selected_ids:
            continue
        category_id = int(annotation["category_id"])
        raw_name = category_lookup.get(category_id, f"unknown_{category_id}")
        if category_id not in coco_map:
            skipped_classes[normalize_class_name(raw_name)] += 1
            continue
        image_info = image_lookup[image_id]
        bbox = annotation_bbox(annotation)
        if bbox is None:
            skipped_annotations += 1
            continue
        clipped = clip_bbox(*bbox, image_width=int(image_info["width"]), image_height=int(image_info["height"]))
        if clipped is None:
            skipped_annotations += 1
            continue
        line = yolo_line(coco_map[category_id], clipped, int(image_info["width"]), int(image_info["height"]))
        labels_by_image[image_id].append(line)
        class_counts[coco_names[category_id]] += 1
        if len(sample_lines) < 8:
            sample_lines.append(line)

    reports_dir = args.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    train_image_count = 0
    val_image_count = 0
    copied_images = 0

    for image_id in image_ids:
        image_info = image_lookup[image_id]
        split = split_by_image[image_id]
        image_path = resolve_image_path(args.image_dir, str(image_info["file_name"]))
        if image_path is None:
            skipped_annotations += len(labels_by_image[image_id])
            labels_by_image[image_id] = []
            continue
        image_name = image_path.name
        image_dst = args.output_dir / "images" / split / image_name
        label_dst = args.output_dir / "labels" / split / f"{Path(image_name).stem}.txt"
        if not image_dst.exists():
            prepare_image_destination(image_path, image_dst, copy_images=args.copy_images or not args.symlink_images, symlink_images=args.symlink_images)
            copied_images += 1
        label_dst.parent.mkdir(parents=True, exist_ok=True)
        write_text(label_dst, labels_by_image[image_id], overwrite=args.overwrite_labels or True)
        if split == "train":
            train_image_count += 1
        else:
            val_image_count += 1

    dataset_yaml = args.output_dir / "dataset.yaml"
    yaml_text = "\n".join([
        f"path: {args.output_dir}",
        "train: images/train",
        "val: images/val",
        "names:",
        *[f"  {index}: {name}" for index, name in enumerate(class_names)],
        "",
    ])
    dataset_yaml.write_text(yaml_text, encoding="utf-8")

    report = {
        "class_map_json": str(class_map_path),
        "coco_json": str(args.coco_json),
        "image_dir": str(args.image_dir),
        "output_dir": str(args.output_dir),
        "total_images_in_coco": len(images),
        "selected_images": len(image_ids),
        "train_images": train_image_count,
        "val_images": val_image_count,
        "total_annotations_in_coco": len(annotations),
        "written_target_annotations": int(sum(class_counts.values())),
        "class_counts": dict(sorted(class_counts.items())),
        "skipped_annotations": skipped_annotations,
        "skipped_non_target_class_counts": dict(sorted(skipped_classes.items())),
        "sample_label_lines": sample_lines,
        "copied_or_linked_images": copied_images,
        "yolo_class_names": class_names,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
    }
    latest_report = reports_dir / f"{args.report_name}_latest.json"
    this_run_report = reports_dir / f"{args.report_name}_this_run.json"
    write_json(latest_report, report)
    write_json(this_run_report, report)

    print(json.dumps(report, indent=2))
    print(f"dataset_yaml={dataset_yaml}")
    print(f"latest_report={latest_report}")
    print(f"this_run_report={this_run_report}")


if __name__ == "__main__":
    main()




