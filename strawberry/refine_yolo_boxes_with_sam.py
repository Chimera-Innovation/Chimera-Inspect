#!/usr/bin/env python3
"""
Refine YOLO fruit and flower boxes with MobileSAM masks.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from huggingface_hub import hf_hub_download
from mobile_sam import SamPredictor, sam_model_registry

from strawberry_seg_dataset import padded_square_box


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-yaml", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--class-map-json", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-path", default="")
    parser.add_argument("--model-type", default="vit_t")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prompt-padding-ratio", type=float, default=0.05)
    parser.add_argument("--context-padding", type=float, default=0.35)
    parser.add_argument("--tight-padding", type=int, default=2)
    parser.add_argument("--min-mask-area", type=int, default=24)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--save-overlays", action="store_true")
    return parser


def resolve_device(device_arg: str) -> str:
    lowered = str(device_arg).strip().lower()
    if lowered == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if lowered.isdigit():
        return f"cuda:{lowered}"
    return str(device_arg)


def resolve_checkpoint(checkpoint_path: str) -> str:
    if checkpoint_path:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        return str(path)
    local_candidate = Path(__file__).with_name("mobile_sam.pt")
    if local_candidate.exists():
        return str(local_candidate)
    try:
        return hf_hub_download(repo_id="dhkim2810/MobileSAM", filename="mobile_sam.pt")
    except Exception as exc:
        raise RuntimeError(
            "Could not resolve MobileSAM checkpoint. Provide --checkpoint-path or place mobile_sam.pt next to this script. "
            f"Underlying error: {exc}"
        ) from exc


def load_dataset_yaml(path: Path) -> Dict[str, object]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid dataset yaml: {path}")
    return data


def load_class_names(dataset_yaml: Optional[Path], class_map_json: Optional[Path]) -> Dict[int, str]:
    if dataset_yaml is not None:
        data = load_dataset_yaml(dataset_yaml)
        raw_names = data.get("names", {})
        if isinstance(raw_names, dict):
            return {int(key): str(value) for key, value in raw_names.items()}
        return {index: str(value) for index, value in enumerate(raw_names)}
    mapping_path = class_map_json or Path(__file__).with_name("fruit_yolo_class_map.json")
    data = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
    names = [str(name) for name in data["yolo_class_names"]]
    return {index: name for index, name in enumerate(names)}


def resolve_dirs(args: argparse.Namespace) -> Tuple[Path, Path, Dict[int, str]]:
    class_names = load_class_names(args.dataset_yaml, args.class_map_json)
    if args.dataset_yaml is not None:
        data = load_dataset_yaml(args.dataset_yaml)
        root = Path(str(data.get("path", args.dataset_yaml.parent))).resolve()
        image_dir = root / str(data[args.split])
        labels_dir = root / str(data[args.split]).replace("images", "labels")
        return image_dir, labels_dir, class_names
    if args.image_dir is None or args.labels_dir is None:
        raise ValueError("Provide either --dataset-yaml or both --image-dir and --labels-dir")
    return args.image_dir, args.labels_dir, class_names


def parse_yolo_label_line(line: str, image_width: int, image_height: int) -> Optional[Tuple[int, Tuple[int, int, int, int]]]:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    class_id = int(float(parts[0]))
    cx, cy, bw, bh = [float(value) for value in parts[1:]]
    box_w = bw * image_width
    box_h = bh * image_height
    left = int(round(cx * image_width - box_w / 2.0))
    top = int(round(cy * image_height - box_h / 2.0))
    right = int(round(cx * image_width + box_w / 2.0))
    bottom = int(round(cy * image_height + box_h / 2.0))
    left = max(0, min(image_width - 1, left))
    top = max(0, min(image_height - 1, top))
    right = max(left + 1, min(image_width, right))
    bottom = max(top + 1, min(image_height, bottom))
    return class_id, (left, top, right, bottom)


def padded_box(box: Tuple[int, int, int, int], width: int, height: int, ratio: float) -> Tuple[int, int, int, int]:
    left, top, right, bottom = box
    box_w = max(1, right - left)
    box_h = max(1, bottom - top)
    pad_w = int(round(box_w * ratio))
    pad_h = int(round(box_h * ratio))
    return (
        max(0, left - pad_w),
        max(0, top - pad_h),
        min(width, right + pad_w),
        min(height, bottom + pad_h),
    )


def crop_array(array: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = box
    return array[top:bottom, left:right]


def choose_best_mask(masks: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, float]:
    if masks.ndim == 2:
        return masks.astype(bool), float(scores[0] if np.ndim(scores) else scores)
    best_index = int(np.argmax(scores))
    return masks[best_index].astype(bool), float(scores[best_index])


def mask_box(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def save_rows_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def overlay_mask(image: np.ndarray, mask: np.ndarray, box: Tuple[int, int, int, int], class_name: str) -> np.ndarray:
    result = image.copy()
    green = np.zeros_like(result)
    green[:, :, 1] = 180
    mask_crop = crop_array(mask.astype(np.uint8) * 255, box) > 0
    image_crop = result[box[1]:box[3], box[0]:box[2]]
    blend = cv2.addWeighted(image_crop, 0.65, green[box[1]:box[3], box[0]:box[2]], 0.35, 0.0)
    image_crop[mask_crop] = blend[mask_crop]
    cv2.putText(result, class_name, (box[0], max(20, box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return result


def main() -> None:
    args = build_parser().parse_args()
    image_dir, labels_dir, class_names = resolve_dirs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = resolve_checkpoint(args.checkpoint_path)
    device = resolve_device(args.device)
    sam = sam_model_registry[args.model_type](checkpoint=checkpoint_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    tight_root = args.output_dir / "tight_images"
    context_root = args.output_dir / "context_images"
    mask_root = args.output_dir / "masks"
    overlay_root = args.output_dir / "overlays"
    for root in [tight_root, context_root, mask_root]:
        root.mkdir(parents=True, exist_ok=True)
    if args.save_overlays:
        overlay_root.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    if args.limit_images is not None:
        image_paths = image_paths[: args.limit_images]

    rows: List[Dict[str, object]] = []
    class_counts: Counter[str] = Counter()
    skipped_empty_labels = 0
    skipped_small_masks = 0
    skipped_invalid_masks = 0

    for image_path in image_paths:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        predictor.set_image(image_rgb)
        height, width = image_rgb.shape[:2]
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists() or not label_path.read_text(encoding='utf-8').strip():
            skipped_empty_labels += 1
            continue

        for instance_index, raw_line in enumerate(label_path.read_text(encoding='utf-8').splitlines(), start=1):
            parsed = parse_yolo_label_line(raw_line, width, height)
            if parsed is None:
                continue
            class_id, yolo_box = parsed
            class_name = class_names.get(class_id, str(class_id))
            prompt_box = np.array(padded_box(yolo_box, width, height, args.prompt_padding_ratio), dtype=np.float32)
            masks, scores, _ = predictor.predict(box=prompt_box, multimask_output=True)
            best_mask, best_score = choose_best_mask(masks, scores)
            best_mask = best_mask.astype(bool)
            area = int(best_mask.sum())
            if area < args.min_mask_area:
                skipped_small_masks += 1
                continue
            refined = mask_box(best_mask)
            if refined is None:
                skipped_invalid_masks += 1
                continue
            tight_box = padded_box(refined, width, height, args.tight_padding / max(1, max(refined[2] - refined[0], refined[3] - refined[1]))) if args.tight_padding > 0 else refined
            tight_box = (
                max(0, refined[0] - args.tight_padding),
                max(0, refined[1] - args.tight_padding),
                min(width, refined[2] + args.tight_padding),
                min(height, refined[3] + args.tight_padding),
            )
            context_box = padded_square_box(refined, width, height, args.context_padding)

            class_tight_dir = tight_root / class_name
            class_context_dir = context_root / class_name
            class_mask_dir = mask_root / class_name
            class_tight_dir.mkdir(parents=True, exist_ok=True)
            class_context_dir.mkdir(parents=True, exist_ok=True)
            class_mask_dir.mkdir(parents=True, exist_ok=True)

            base_name = f"{image_path.stem}_{class_name}_{instance_index:03d}"
            tight_image_path = class_tight_dir / f"{base_name}.png"
            context_image_path = class_context_dir / f"{base_name}.png"
            mask_path = class_mask_dir / f"{base_name}.png"

            cv2.imwrite(str(tight_image_path), crop_array(image_bgr, tight_box))
            cv2.imwrite(str(context_image_path), crop_array(image_bgr, context_box))
            cv2.imwrite(str(mask_path), (best_mask.astype(np.uint8) * 255))

            overlay_path = ""
            if args.save_overlays:
                class_overlay_dir = overlay_root / class_name
                class_overlay_dir.mkdir(parents=True, exist_ok=True)
                overlay_img = overlay_mask(image_bgr, best_mask, context_box, class_name)
                overlay_file = class_overlay_dir / f"{base_name}.png"
                cv2.imwrite(str(overlay_file), crop_array(overlay_img, context_box))
                overlay_path = str(overlay_file)

            rows.append({
                "instance_id": base_name,
                "image_id": image_path.stem,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "class_id": class_id,
                "class_name": class_name,
                "sam_score": best_score,
                "mask_area": area,
                "yolo_left": yolo_box[0],
                "yolo_top": yolo_box[1],
                "yolo_right": yolo_box[2],
                "yolo_bottom": yolo_box[3],
                "refined_left": refined[0],
                "refined_top": refined[1],
                "refined_right": refined[2],
                "refined_bottom": refined[3],
                "tight_left": tight_box[0],
                "tight_top": tight_box[1],
                "tight_right": tight_box[2],
                "tight_bottom": tight_box[3],
                "context_left": context_box[0],
                "context_top": context_box[1],
                "context_right": context_box[2],
                "context_bottom": context_box[3],
                "tight_image_path": str(tight_image_path),
                "context_image_path": str(context_image_path),
                "mask_path": str(mask_path),
                "overlay_path": overlay_path,
            })
            class_counts[class_name] += 1

    manifest_csv = args.output_dir / "sam_refined_manifest.csv"
    manifest_json = args.output_dir / "sam_refined_manifest.json"
    report_json = args.output_dir / "sam_refine_report.json"
    save_rows_csv(manifest_csv, rows)
    manifest_json.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    report = {
        "dataset_yaml": str(args.dataset_yaml) if args.dataset_yaml else "",
        "image_dir": str(image_dir),
        "labels_dir": str(labels_dir),
        "output_dir": str(args.output_dir),
        "checkpoint_path": checkpoint_path,
        "model_type": args.model_type,
        "device": device,
        "images_considered": len(image_paths),
        "refined_instances": len(rows),
        "class_counts": dict(sorted(class_counts.items())),
        "skipped_empty_labels": skipped_empty_labels,
        "skipped_small_masks": skipped_small_masks,
        "skipped_invalid_masks": skipped_invalid_masks,
    }
    report_json.write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(json.dumps(report, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_json={manifest_json}")
    print(f"report_json={report_json}")


if __name__ == "__main__":
    main()

