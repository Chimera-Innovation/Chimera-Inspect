#!/usr/bin/env python3
"""
Convert strawberry COCO annotations into semantic class-id masks.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
import numpy as np
from pycocotools import mask as mask_utils

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

SEMANTIC_CLASS_ORDER = [
    (0, "background"),
    (1, "detached_fruit"),
    (2, "ripe_fruit"),
    (3, "unripe_fruit"),
    (4, "small_green"),
    (5, "large_green"),
    (6, "calyx"),
    (7, "flower"),
    (8, "stem"),
    (9, "bud"),
    (10, "leaf"),
]

SEMANTIC_NAME_TO_ID = {name: idx for idx, name in SEMANTIC_CLASS_ORDER}
PREVIEW_COLORS = {
    0: (0, 0, 0),
    1: (38, 38, 220),
    2: (30, 30, 255),
    3: (90, 150, 255),
    4: (70, 210, 160),
    5: (50, 170, 70),
    6: (80, 255, 255),
    7: (255, 255, 255),
    8: (80, 140, 180),
    9: (180, 220, 80),
    10: (30, 120, 30),
}


class SimpleProgress:
    def __init__(self, iterable, total: int, enabled: bool = True):
        self.iterable = iterable
        self.total = total
        self.enabled = enabled
        self.index = 0

    def __iter__(self):
        for item in self.iterable:
            self.index += 1
            if self.enabled:
                print(f"[{self.index}/{self.total}]", flush=True)
            yield item

    def write(self, message: str) -> None:
        print(message, flush=True)

    def set_postfix_str(self, _message: str) -> None:
        return None

    def close(self) -> None:
        return None


def make_progress(iterable, total: int):
    if tqdm is not None:
        return tqdm(iterable, total=total, dynamic_ncols=True, smoothing=0.05)
    return SimpleProgress(iterable, total=total)


def progress_write(progress, message: str) -> None:
    if hasattr(progress, "write"):
        progress.write(message)
    else:
        print(message, flush=True)


def normalize_name(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def build_category_mapping(categories: Iterable[dict]) -> Dict[int, int]:
    normalized_to_semantic = {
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
    mapping: Dict[int, int] = {}
    unknown = []
    for cat in categories:
        normalized = normalize_name(cat["name"])
        if normalized not in normalized_to_semantic:
            unknown.append({"category_id": cat["id"], "name": cat["name"]})
            continue
        mapping[int(cat["id"])] = normalized_to_semantic[normalized]
    if unknown:
        raise ValueError(f"Unsupported COCO categories: {unknown}")
    return mapping


def decode_segmentation(segmentation, height: int, width: int) -> np.ndarray:
    if segmentation is None:
        raise ValueError("Missing segmentation")

    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        decoded = mask_utils.decode(rles)
        if decoded.ndim == 3:
            decoded = np.any(decoded, axis=2)
        return decoded.astype(bool)

    if isinstance(segmentation, dict):
        counts = segmentation.get("counts")
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(segmentation, height, width)
        else:
            rle = segmentation
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = decoded[:, :, 0]
        return decoded.astype(bool)

    raise ValueError(f"Unsupported segmentation type: {type(segmentation)!r}")


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for class_id, bgr in PREVIEW_COLORS.items():
        color[mask == class_id] = bgr
    return color


def write_image_atomic(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
    if not cv2.imwrite(str(temp_path), image):
        raise RuntimeError(f"Failed to write temporary image: {temp_path}")
    os.replace(temp_path, path)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp_path, path)


def is_valid_mask_file(path: Path, height: int, width: int) -> bool:
    if not path.exists():
        return False
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return mask is not None and mask.ndim == 2 and mask.shape == (height, width)


def is_valid_preview_file(path: Path, height: int, width: int) -> bool:
    if not path.exists():
        return False
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return image is not None and image.shape[:2] == (height, width)


def scan_mask_totals(masks_dir: Path) -> Dict[str, object]:
    class_pixel_totals = Counter()
    valid_masks = 0
    invalid_masks = []
    for mask_path in sorted(masks_dir.glob("*.png")):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2:
            invalid_masks.append(str(mask_path))
            continue
        valid_masks += 1
        counts = Counter(int(x) for x in mask.reshape(-1))
        for class_id, pixels in counts.items():
            class_pixel_totals[class_id] += int(pixels)
    return {
        "valid_mask_files": valid_masks,
        "invalid_mask_files": invalid_masks,
        "class_pixel_totals": {str(idx): int(pixels) for idx, pixels in class_pixel_totals.items()},
        "class_pixel_totals_named": {
            dict(SEMANTIC_CLASS_ORDER).get(idx, f"class_{idx}"): int(pixels)
            for idx, pixels in class_pixel_totals.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-json", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--emit-previews", action="store_true")
    parser.add_argument("--preview-alpha", type=float, default=0.35)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_json = args.coco_json.resolve()
    image_dir = args.image_dir.resolve()
    output_dir = args.output_dir.resolve()
    masks_dir = output_dir / "masks"
    previews_dir = output_dir / "previews"
    reports_dir = output_dir / "reports"
    masks_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    if args.emit_previews:
        previews_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(coco_json.read_text(encoding="utf-8"))
    category_mapping = build_category_mapping(data["categories"])
    anns_by_image: Dict[int, List[dict]] = defaultdict(list)
    seg_type_counter = Counter()
    weird_iscrowd = []

    for ann in data["annotations"]:
        image_id = int(ann["image_id"])
        anns_by_image[image_id].append(ann)
        segmentation = ann.get("segmentation")
        if isinstance(segmentation, list):
            seg_type_counter["polygon"] += 1
        elif isinstance(segmentation, dict):
            counts = segmentation.get("counts")
            if isinstance(counts, list):
                seg_type_counter["rle_uncompressed"] += 1
            else:
                seg_type_counter["rle_compressed"] += 1
        else:
            seg_type_counter["other"] += 1
        if ann.get("iscrowd") not in (0, 1):
            weird_iscrowd.append({"annotation_id": ann.get("id"), "iscrowd": ann.get("iscrowd")})

    images = list(data["images"])
    if args.limit is not None:
        images = images[: args.limit]

    total_images = len(images)
    print(f"Resolved COCO JSON: {coco_json}", flush=True)
    print(f"Resolved image directory: {image_dir}", flush=True)
    print(f"Resolved output directory: {output_dir}", flush=True)
    print(f"Images in this run: {total_images}", flush=True)
    print(f"Annotations available: {len(data['annotations'])}", flush=True)
    print(f"Resume mode: {'on' if args.resume and not args.overwrite_existing else 'off'}", flush=True)
    print(f"Overwrite existing: {'yes' if args.overwrite_existing else 'no'}", flush=True)

    run_stats = {
        "total_images": total_images,
        "processed_this_run": 0,
        "skipped_existing_masks": 0,
        "skipped_missing_image": 0,
        "failed": 0,
        "previews_written": 0,
        "previews_skipped": 0,
        "failed_images": [],
        "missing_images": [],
        "skipped_annotations": [],
    }
    image_reports = []

    progress = make_progress(images, total_images)
    for image_index, image_info in enumerate(progress, start=1):
        image_id = int(image_info["id"])
        width = int(image_info["width"])
        height = int(image_info["height"])
        file_name = image_info["file_name"]
        image_path = image_dir / file_name
        mask_path = masks_dir / f"{Path(file_name).stem}.png"
        preview_path = previews_dir / f"{Path(file_name).stem}.png"

        if not image_path.exists():
            run_stats["skipped_missing_image"] += 1
            run_stats["missing_images"].append(file_name)
            progress_write(progress, f"WARNING missing image: {image_path}")
            continue

        valid_mask_exists = is_valid_mask_file(mask_path, height, width)
        valid_preview_exists = args.emit_previews and is_valid_preview_file(preview_path, height, width)

        regenerate_mask = args.overwrite_existing or not valid_mask_exists or not args.resume
        semantic_mask = None

        if regenerate_mask:
            semantic_mask = np.zeros((height, width), dtype=np.uint8)
            anns = anns_by_image.get(image_id, [])
            anns = sorted(anns, key=lambda ann: category_mapping.get(int(ann["category_id"]), 0), reverse=True)
            try:
                for ann in anns:
                    ann_id = int(ann.get("id", -1))
                    category_id = int(ann["category_id"])
                    semantic_id = category_mapping.get(category_id)
                    if semantic_id is None:
                        run_stats["skipped_annotations"].append({"annotation_id": ann_id, "reason": "unknown_category", "category_id": category_id})
                        continue
                    try:
                        decoded = decode_segmentation(ann.get("segmentation"), height, width)
                    except Exception as exc:
                        run_stats["skipped_annotations"].append({"annotation_id": ann_id, "reason": "decode_failed", "error": str(exc)})
                        continue
                    semantic_mask[decoded] = semantic_id
                write_image_atomic(mask_path, semantic_mask)
                run_stats["processed_this_run"] += 1
            except Exception as exc:
                run_stats["failed"] += 1
                run_stats["failed_images"].append({"file_name": file_name, "error": str(exc)})
                progress_write(progress, f"WARNING failed image: {file_name} :: {exc}")
                continue
        else:
            run_stats["skipped_existing_masks"] += 1

        if args.emit_previews:
            regenerate_preview = args.overwrite_existing or not valid_preview_exists or not args.resume
            if regenerate_preview:
                if semantic_mask is None:
                    semantic_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                preview = colorize_mask(semantic_mask)
                raw = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if raw is not None and raw.shape[:2] == semantic_mask.shape[:2]:
                    preview = cv2.addWeighted(raw, 1.0 - args.preview_alpha, preview, args.preview_alpha, 0.0)
                write_image_atomic(preview_path, preview)
                run_stats["previews_written"] += 1
            else:
                run_stats["previews_skipped"] += 1

        image_reports.append({
            "image_id": image_id,
            "file_name": file_name,
            "width": width,
            "height": height,
            "annotation_count": len(anns_by_image.get(image_id, [])),
            "mask_path": str(mask_path),
            "preview_path": str(preview_path) if args.emit_previews else None,
            "mask_generated_this_run": regenerate_mask,
        })

        if hasattr(progress, 'set_postfix_str') and args.progress_every > 0 and (image_index == 1 or image_index % args.progress_every == 0 or image_index == total_images):
            progress.set_postfix_str(f"processed={run_stats['processed_this_run']} skipped={run_stats['skipped_existing_masks']} failed={run_stats['failed']}")
        if args.progress_every > 0 and (image_index == 1 or image_index % args.progress_every == 0 or image_index == total_images):
            progress_write(progress, f"[{image_index}/{total_images}] processed_this_run={run_stats['processed_this_run']} skipped_existing={run_stats['skipped_existing_masks']} missing={run_stats['skipped_missing_image']} failed={run_stats['failed']} previews_written={run_stats['previews_written']} previews_skipped={run_stats['previews_skipped']}")

    if hasattr(progress, 'close'):
        progress.close()

    class_map = {
        "semantic_id_to_name": {str(idx): name for idx, name in SEMANTIC_CLASS_ORDER},
        "semantic_name_to_id": SEMANTIC_NAME_TO_ID,
        "coco_category_to_semantic_id": {str(k): v for k, v in category_mapping.items()},
        "preview_bgr_colors": {str(k): list(v) for k, v in PREVIEW_COLORS.items()},
    }
    write_json_atomic(reports_dir / "class_map.json", class_map)

    directory_state = scan_mask_totals(masks_dir)
    latest_report = {
        "coco_json": str(coco_json),
        "image_dir": str(image_dir),
        "output_dir": str(output_dir),
        "annotation_count": len(data["annotations"]),
        "segmentation_type_counts": dict(seg_type_counter),
        "weird_iscrowd": weird_iscrowd,
        "directory_state": directory_state,
        "run_summary": run_stats,
        "images": image_reports,
    }
    this_run_report = {
        **latest_report,
        "report_type": "this_run",
    }

    write_json_atomic(reports_dir / "conversion_report_this_run.json", this_run_report)
    write_json_atomic(reports_dir / "conversion_report_latest.json", {**latest_report, "report_type": "latest_directory_state"})

    print("Conversion complete", flush=True)
    print(f"total images: {run_stats['total_images']}", flush=True)
    print(f"processed this run: {run_stats['processed_this_run']}", flush=True)
    print(f"skipped because already existed: {run_stats['skipped_existing_masks']}", flush=True)
    print(f"skipped because missing image: {run_stats['skipped_missing_image']}", flush=True)
    print(f"failed: {run_stats['failed']}", flush=True)
    print(f"previews written: {run_stats['previews_written']}", flush=True)
    print(f"previews skipped: {run_stats['previews_skipped']}", flush=True)
    print(f"masks dir: {masks_dir}", flush=True)
    print(f"latest report: {reports_dir / 'conversion_report_latest.json'}", flush=True)
    print(f"this-run report: {reports_dir / 'conversion_report_this_run.json'}", flush=True)


if __name__ == "__main__":
    main()
