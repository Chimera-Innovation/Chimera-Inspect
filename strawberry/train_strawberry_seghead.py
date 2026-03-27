#!/usr/bin/env python3
"""
Train a strawberry semantic segmentation head on top of frozen MobileSAM embeddings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from mobile_sam import sam_model_registry
from torch.utils.data import DataLoader, Subset, random_split

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from strawberry_seg_dataset import (  # noqa: E402
    StrawberrySegDataset,
    load_class_map,
    normalize_class_name,
    parse_int_list,
    parse_name_list,
)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class AdaptiveLinearSegHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, norm: str = "layernorm") -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels) if norm == "batchnorm" else ChannelLayerNorm(in_channels)
        self.proj = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


class SimpleSegHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(128, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.relu(self.bn1(self.conv1(x))))


def build_head(head_name: str, in_channels: int, num_classes: int) -> nn.Module:
    if head_name == "adaptive_linear":
        return AdaptiveLinearSegHead(in_channels=in_channels, num_classes=num_classes)
    if head_name == "simple":
        return SimpleSegHead(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unsupported head: {head_name}")


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_checkpoint(checkpoint_path: str) -> str:
    if checkpoint_path:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        return str(path)

    local_candidate = THIS_DIR / "mobile_sam.pt"
    if local_candidate.exists():
        return str(local_candidate)

    try:
        return hf_hub_download(repo_id="dhkim2810/MobileSAM", filename="mobile_sam.pt")
    except Exception as exc:
        raise RuntimeError(
            "Could not resolve MobileSAM checkpoint. Provide --checkpoint-path or place mobile_sam.pt next to this script. "
            f"Underlying error: {exc}"
        ) from exc


def get_embeddings(batch_images: torch.Tensor, sam: nn.Module, device: str) -> torch.Tensor:
    embeddings = []
    target_size = sam.image_encoder.img_size
    for image in batch_images:
        image_np = image.permute(1, 2, 0).cpu().numpy()
        image_np = (image_np * 255.0).astype(np.uint8)
        resized = torch.as_tensor(image_np, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        resized = F.interpolate(resized, size=(target_size, target_size), mode="bilinear", align_corners=False) / 255.0
        embeddings.append(sam.image_encoder(resized.to(device)))
    return torch.cat(embeddings, dim=0)


def weighted_ce_loss(logits: torch.Tensor, targets: torch.Tensor, class_weights: torch.Tensor | None, small_object_classes: Sequence[int], small_object_weight: float, ignore_index: int) -> torch.Tensor:
    valid_mask = targets != ignore_index
    safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
    per_pixel = F.cross_entropy(logits, safe_targets, reduction="none")
    weights = torch.ones_like(per_pixel, dtype=torch.float32)
    if class_weights is not None:
        weights = weights * class_weights.to(logits.device)[safe_targets]
    if small_object_classes:
        small_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        for class_id in small_object_classes:
            small_mask |= safe_targets == class_id
        weights = torch.where(small_mask, weights * small_object_weight, weights)
    weights = torch.where(valid_mask, weights, torch.zeros_like(weights))
    return (per_pixel * weights).sum() / torch.clamp(weights.sum(), min=1.0)


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int, class_weights: torch.Tensor | None, ignore_index: int) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    valid_mask = (targets != ignore_index).float().view(-1)
    safe_targets = torch.where(targets != ignore_index, targets, torch.zeros_like(targets))
    total = 0.0
    weight_total = 0.0
    for class_id in range(num_classes):
        pred = probs[:, class_id].contiguous().view(-1) * valid_mask
        truth = ((safe_targets == class_id).float().view(-1)) * valid_mask
        if truth.sum() == 0 and pred.sum() == 0:
            continue
        inter = (pred * truth).sum()
        denom = pred.sum() + truth.sum()
        loss = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
        weight = 1.0 if class_weights is None else float(class_weights[class_id].item())
        total += loss * weight
        weight_total += weight
    return logits.new_tensor(0.0) if weight_total == 0 else total / weight_total


def combo_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int, class_weights: torch.Tensor | None, small_object_classes: Sequence[int], small_object_weight: float, ce_weight: float, dice_weight: float, ignore_index: int) -> torch.Tensor:
    ce = weighted_ce_loss(logits, targets, class_weights, small_object_classes, small_object_weight, ignore_index)
    dice = dice_loss(logits, targets, num_classes, class_weights, ignore_index)
    return ce_weight * ce + dice_weight * dice


def compute_segmentation_metrics(preds: np.ndarray, labels: np.ndarray, num_classes: int, ignore_index: int) -> Dict[str, object]:
    valid = labels != ignore_index
    preds = preds[valid]
    labels = labels[valid]

    if labels.size == 0:
        nan_list = [float("nan")] * num_classes
        return {
            "pixel_accuracy": float("nan"),
            "per_class_precision": nan_list,
            "per_class_recall": nan_list,
            "per_class_dice": nan_list,
            "per_class_iou": nan_list,
        }

    encoded = labels.astype(np.int64) * num_classes + preds.astype(np.int64)
    confusion = np.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(confusion).astype(np.float64)
    pred_totals = confusion.sum(axis=0).astype(np.float64)
    label_totals = confusion.sum(axis=1).astype(np.float64)
    fp = pred_totals - tp
    fn = label_totals - tp
    union = tp + fp + fn

    precision = np.full(num_classes, np.nan, dtype=np.float64)
    recall = np.full(num_classes, np.nan, dtype=np.float64)
    dice = np.full(num_classes, np.nan, dtype=np.float64)
    iou = np.full(num_classes, np.nan, dtype=np.float64)

    precision_den = tp + fp
    recall_den = tp + fn
    dice_den = 2.0 * tp + fp + fn

    np.divide(tp, precision_den, out=precision, where=precision_den > 0)
    np.divide(tp, recall_den, out=recall, where=recall_den > 0)
    np.divide(2.0 * tp, dice_den, out=dice, where=dice_den > 0)
    np.divide(tp, union, out=iou, where=union > 0)

    missing_gt = label_totals == 0
    precision[missing_gt] = np.nan
    recall[missing_gt] = np.nan
    dice[missing_gt] = np.nan
    iou[missing_gt] = np.nan

    pixel_accuracy = float(tp.sum() / max(1.0, float(confusion.sum())))
    return {
        "pixel_accuracy": pixel_accuracy,
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_dice": dice.tolist(),
        "per_class_iou": iou.tolist(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--class-map", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-path", type=str, default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--train-split", type=float, default=0.8)
    parser.add_argument("--head", choices=["adaptive_linear", "simple"], default="adaptive_linear")
    parser.add_argument("--sample-mode", choices=["full_frame", "tiles", "objects", "mixed_full_and_focus"], default="full_frame")
    parser.add_argument("--enable-focus-crops", action="store_true")
    parser.add_argument("--focus-classes", type=str, default="ripe fruit,unripe fruit,small green,large green,detached fruit,flower")
    parser.add_argument("--focus-prob", type=float, default=0.5)
    parser.add_argument("--focus-padding", type=float, default=0.25)
    parser.add_argument("--min-focus-area-px", type=int, default=36)
    parser.add_argument("--leaf-context-prob", type=float, default=0.15)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--horizontal-flip-prob", type=float, default=0.5)
    parser.add_argument("--vertical-flip-prob", type=float, default=0.0)
    parser.add_argument("--brightness-jitter", type=float, default=0.08)
    parser.add_argument("--contrast-jitter", type=float, default=0.08)
    parser.add_argument("--saturation-jitter", type=float, default=0.08)
    parser.add_argument("--blur-prob", type=float, default=0.0)
    parser.add_argument("--small-object-classes", type=str, default="1,2,3,4,6,7,8,9")
    parser.add_argument("--small-object-weight", type=float, default=1.5)
    parser.add_argument("--class-weights", type=str, default="")
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--use-bed-row-roi", action="store_true")
    parser.add_argument("--roi-margin-ratio", type=float, default=0.12)
    parser.add_argument("--detached-margin-ratio", type=float, default=0.18)
    parser.add_argument("--roi-min-foreground-px", type=int, default=64)
    parser.add_argument("--ignore-outside-roi", action="store_true")
    parser.add_argument("--corrections-json", type=Path, default=None)
    parser.add_argument("--ignore-index", type=int, default=255)
    return parser


def parse_class_weights(text: str, num_classes: int) -> torch.Tensor | None:
    if not text:
        return None
    parts = [float(part.strip()) for part in text.split(",") if part.strip()]
    if len(parts) != num_classes:
        raise ValueError(f"Expected {num_classes} class weights, got {len(parts)}")
    return torch.tensor(parts, dtype=torch.float32)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def maybe_make_writer(enabled: bool, log_dir: Path):
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:
        print(f"TensorBoard disabled: {exc}")
        return None
    return SummaryWriter(log_dir=str(log_dir))


def collate_seg_batch(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    masks = torch.stack([item[1] for item in batch], dim=0)
    metadata = [item[2] for item in batch]
    return images, masks, metadata


def subset_sampling_summary(dataset: StrawberrySegDataset, subset: Subset) -> Dict[str, object]:
    kind_counts = Counter()
    focus_counts = Counter()
    for idx in subset.indices:
        sample = dataset.samples[idx]
        kind_counts[sample.sample_kind] += 1
        if sample.object_class_name:
            focus_counts[sample.object_class_name] += 1
    total = sum(kind_counts.values())
    return {
        "sample_count": total,
        "sample_kind_counts": dict(kind_counts),
        "focus_crop_counts_by_class": dict(focus_counts),
        "full_frame_fraction": float(kind_counts.get("full_frame", 0) / total) if total else 0.0,
        "focus_fraction": float(sum(count for kind, count in kind_counts.items() if kind != "full_frame") / total) if total else 0.0,
    }


def limit_subset_indices(dataset: StrawberrySegDataset, indices: List[int], max_samples: int, preserve_full_frame_mix: bool) -> List[int]:
    if max_samples is None or len(indices) <= max_samples:
        return list(indices)
    if not preserve_full_frame_mix:
        return list(indices[:max_samples])

    full_indices = [idx for idx in indices if dataset.samples[idx].sample_kind == "full_frame"]
    focus_indices = [idx for idx in indices if dataset.samples[idx].sample_kind != "full_frame"]
    if not full_indices or not focus_indices:
        return list(indices[:max_samples])

    full_target = max(1, min(len(full_indices), max_samples // 4))
    focus_target = max_samples - full_target
    selected = list(full_indices[:full_target])
    selected.extend(focus_indices[:focus_target])
    if len(selected) < max_samples:
        selected_set = set(selected)
        remaining = [idx for idx in indices if idx not in selected_set]
        selected.extend(remaining[: max_samples - len(selected)])
    return selected[:max_samples]


def metrics_by_name(values: Sequence[float], class_map: Dict[str, int], names: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name in names:
        normalized = normalize_class_name(name)
        class_id = class_map.get(normalized)
        out[normalized] = float(values[class_id]) if class_id is not None and class_id < len(values) else float("nan")
    return out


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "training_metrics.json"
    latest_ckpt = output_dir / "strawberry_seghead_latest.pt"
    best_ckpt = output_dir / "strawberry_seghead_best.pt"

    class_map = load_class_map(args.class_map)
    num_classes = max(class_map.values()) + 1
    class_weights = parse_class_weights(args.class_weights, num_classes)
    small_object_classes = parse_int_list(args.small_object_classes)
    focus_class_names = parse_name_list(args.focus_classes)
    if args.enable_focus_crops:
        missing_focus = [name for name in focus_class_names if normalize_class_name(name) not in class_map]
        if missing_focus:
            available = ", ".join(sorted(class_map.keys()))
            raise ValueError(f"Missing focus classes in class_map.json: {missing_focus}. Available classes: {available}")
    image_size = (args.image_size, args.image_size)
    device = resolve_device(args.device)

    dataset_mode = {
        "full_frame": "full_frame",
        "tiles": "tiles",
        "objects": "objects",
        "mixed_full_and_focus": "mixed_full_and_focus",
    }[args.sample_mode]

    dataset = StrawberrySegDataset(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        image_size=image_size,
        mode=dataset_mode,
        class_map_path=args.class_map,
        small_class_ids=small_object_classes,
        enable_focus_crops=args.enable_focus_crops,
        focus_class_names=focus_class_names,
        focus_prob=args.focus_prob,
        focus_padding=args.focus_padding,
        min_focus_area_px=args.min_focus_area_px,
        leaf_context_prob=args.leaf_context_prob,
        seed=args.seed,
        augment=args.augment,
        horizontal_flip_prob=args.horizontal_flip_prob,
        vertical_flip_prob=args.vertical_flip_prob,
        brightness_jitter=args.brightness_jitter,
        contrast_jitter=args.contrast_jitter,
        saturation_jitter=args.saturation_jitter,
        blur_prob=args.blur_prob,
        use_bed_row_roi=args.use_bed_row_roi,
        roi_margin_ratio=args.roi_margin_ratio,
        detached_margin_ratio=args.detached_margin_ratio,
        roi_min_foreground_px=args.roi_min_foreground_px,
        ignore_outside_roi=args.ignore_outside_roi,
        corrections_json=args.corrections_json,
        ignore_index=args.ignore_index,
    )
    if len(dataset) < 2:
        raise RuntimeError("Need at least two samples for train/val split.")

    train_size = max(1, int(len(dataset) * args.train_split))
    train_size = min(train_size, len(dataset) - 1)
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))

    preserve_mix = args.sample_mode == "mixed_full_and_focus"
    if args.max_train_samples is not None:
        train_ds.indices = limit_subset_indices(dataset, list(train_ds.indices), args.max_train_samples, preserve_mix)
    if args.max_val_samples is not None:
        val_ds.indices = limit_subset_indices(dataset, list(val_ds.indices), args.max_val_samples, preserve_mix)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_seg_batch)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_seg_batch)

    train_sampling = subset_sampling_summary(dataset, train_ds)
    val_sampling = subset_sampling_summary(dataset, val_ds)
    print(json.dumps({"train_sampling": train_sampling, "val_sampling": val_sampling}, indent=2))

    checkpoint = resolve_checkpoint(args.checkpoint_path)
    sam = sam_model_registry["vit_t"](checkpoint=checkpoint).to(device).eval()
    for param in sam.image_encoder.parameters():
        param.requires_grad = False

    head = build_head(args.head, in_channels=256, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    writer = maybe_make_writer(args.tensorboard, output_dir / "runs")

    config_payload = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    metrics = {
        "config": config_payload,
        "class_map": class_map,
        "dataset_sampling": {
            "all": dataset.sampling_summary,
            "train": train_sampling,
            "val": val_sampling,
        },
        "epochs": [],
    }
    best_val_loss = float("inf")
    patience_counter = 0

    tracked_names = ["leaf", "flower", "ripe_fruit", "unripe_fruit", "small_green", "large_green", "detached_fruit"]
    fruit_ids = [class_map[name] for name in ["detached_fruit", "ripe_fruit", "unripe_fruit", "small_green", "large_green"] if name in class_map]

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        head.train()
        train_loss_total = 0.0
        train_kind_counts = Counter()
        train_focus_counts = Counter()
        train_presence_counts = Counter()
        train_roi_coverage_total = 0.0
        train_ignored_fraction_total = 0.0
        train_correction_samples = 0
        batch_count = 0
        for images, masks, metadata in train_loader:
            batch_count += 1
            for item in metadata:
                train_kind_counts[item.get("sample_kind", "unknown")] += 1
                if item.get("object_class_name"):
                    train_focus_counts[item["object_class_name"]] += 1
                for class_id in item.get("present_class_ids", []):
                    class_name = next((name for name, cid in class_map.items() if cid == class_id), None)
                    if class_name in tracked_names:
                        train_presence_counts[class_name] += 1
                train_roi_coverage_total += float(item.get("roi_coverage_fraction", 1.0))
                train_ignored_fraction_total += float(item.get("ignored_fraction", 0.0))
                if item.get("correction_applied"):
                    train_correction_samples += 1

            images = images.to(device)
            masks = masks.to(device)
            with torch.no_grad():
                features = get_embeddings(images, sam, device)
            logits = head(features)
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            loss = combo_loss(
                logits,
                masks,
                num_classes=num_classes,
                class_weights=class_weights.to(device) if class_weights is not None else None,
                small_object_classes=small_object_classes,
                small_object_weight=args.small_object_weight,
                ce_weight=args.ce_weight,
                dice_weight=args.dice_weight,
                ignore_index=args.ignore_index,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item())

        train_loss = train_loss_total / max(1, len(train_loader))

        head.eval()
        val_loss_total = 0.0
        all_preds: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        with torch.no_grad():
            for images, masks, _metadata in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                features = get_embeddings(images, sam, device)
                logits = head(features)
                logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                loss = combo_loss(
                    logits,
                    masks,
                    num_classes=num_classes,
                    class_weights=class_weights.to(device) if class_weights is not None else None,
                    small_object_classes=small_object_classes,
                    small_object_weight=args.small_object_weight,
                    ce_weight=args.ce_weight,
                    dice_weight=args.dice_weight,
                    ignore_index=args.ignore_index,
                )
                val_loss_total += float(loss.item())
                all_preds.append(torch.argmax(logits, dim=1).cpu().numpy().reshape(-1))
                all_labels.append(masks.cpu().numpy().reshape(-1))

        val_loss = val_loss_total / max(1, len(val_loader))
        pred_arr = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
        label_arr = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
        segmentation_metrics = compute_segmentation_metrics(pred_arr, label_arr, num_classes=num_classes, ignore_index=args.ignore_index)
        ious = segmentation_metrics["per_class_iou"]
        precisions = segmentation_metrics["per_class_precision"]
        recalls = segmentation_metrics["per_class_recall"]
        dices = segmentation_metrics["per_class_dice"]
        pixel_accuracy = float(segmentation_metrics["pixel_accuracy"])
        mean_iou = float(np.nanmean(ious)) if len(ious) else float("nan")
        mean_dice = float(np.nanmean(dices)) if len(dices) else float("nan")
        mean_precision = float(np.nanmean(precisions)) if len(precisions) else float("nan")
        mean_recall = float(np.nanmean(recalls)) if len(recalls) else float("nan")
        fruit_iou = float(np.nanmean([ious[idx] for idx in fruit_ids if idx < len(ious)])) if fruit_ids else float("nan")
        tracked_ious = metrics_by_name(ious, class_map, tracked_names)
        tracked_precisions = metrics_by_name(precisions, class_map, tracked_names)
        tracked_recalls = metrics_by_name(recalls, class_map, tracked_names)
        tracked_dices = metrics_by_name(dices, class_map, tracked_names)
        leaf_iou = tracked_ious.get("leaf", float("nan"))

        total_train_samples = sum(train_kind_counts.values())
        full_frame_fraction = float(train_kind_counts.get("full_frame", 0) / total_train_samples) if total_train_samples else 0.0
        focus_fraction = float(sum(count for kind, count in train_kind_counts.items() if kind != "full_frame") / total_train_samples) if total_train_samples else 0.0
        target_presence_fraction = {name: float(train_presence_counts.get(name, 0) / batch_count) if batch_count else 0.0 for name in tracked_names}
        mean_roi_coverage = float(train_roi_coverage_total / total_train_samples) if total_train_samples else 1.0
        mean_ignored_fraction = float(train_ignored_fraction_total / total_train_samples) if total_train_samples else 0.0

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "pixel_accuracy": pixel_accuracy,
            "mean_precision": mean_precision,
            "mean_recall": mean_recall,
            "mean_dice": mean_dice,
            "mean_iou": mean_iou,
            "fruit_iou": fruit_iou,
            "leaf_iou": leaf_iou,
            "leaf_precision": tracked_precisions.get("leaf", float("nan")),
            "leaf_recall": tracked_recalls.get("leaf", float("nan")),
            "leaf_dice": tracked_dices.get("leaf", float("nan")),
            "flower_precision": tracked_precisions.get("flower", float("nan")),
            "flower_recall": tracked_recalls.get("flower", float("nan")),
            "flower_dice": tracked_dices.get("flower", float("nan")),
            "flower_iou": tracked_ious.get("flower", float("nan")),
            "ripe_fruit_precision": tracked_precisions.get("ripe_fruit", float("nan")),
            "ripe_fruit_recall": tracked_recalls.get("ripe_fruit", float("nan")),
            "ripe_fruit_dice": tracked_dices.get("ripe_fruit", float("nan")),
            "ripe_fruit_iou": tracked_ious.get("ripe_fruit", float("nan")),
            "unripe_fruit_precision": tracked_precisions.get("unripe_fruit", float("nan")),
            "unripe_fruit_recall": tracked_recalls.get("unripe_fruit", float("nan")),
            "unripe_fruit_dice": tracked_dices.get("unripe_fruit", float("nan")),
            "unripe_fruit_iou": tracked_ious.get("unripe_fruit", float("nan")),
            "small_green_precision": tracked_precisions.get("small_green", float("nan")),
            "small_green_recall": tracked_recalls.get("small_green", float("nan")),
            "small_green_dice": tracked_dices.get("small_green", float("nan")),
            "small_green_iou": tracked_ious.get("small_green", float("nan")),
            "large_green_precision": tracked_precisions.get("large_green", float("nan")),
            "large_green_recall": tracked_recalls.get("large_green", float("nan")),
            "large_green_dice": tracked_dices.get("large_green", float("nan")),
            "large_green_iou": tracked_ious.get("large_green", float("nan")),
            "detached_fruit_precision": tracked_precisions.get("detached_fruit", float("nan")),
            "detached_fruit_recall": tracked_recalls.get("detached_fruit", float("nan")),
            "detached_fruit_dice": tracked_dices.get("detached_fruit", float("nan")),
            "detached_fruit_iou": tracked_ious.get("detached_fruit", float("nan")),
            "per_class_precision": {str(idx): value for idx, value in enumerate(precisions)},
            "per_class_recall": {str(idx): value for idx, value in enumerate(recalls)},
            "per_class_dice": {str(idx): value for idx, value in enumerate(dices)},
            "per_class_iou": {str(idx): value for idx, value in enumerate(ious)},
            "train_sampling": {
                "sample_kind_counts": dict(train_kind_counts),
                "focus_crop_counts_by_class": dict(train_focus_counts),
                "full_frame_fraction": full_frame_fraction,
                "focus_fraction": focus_fraction,
                "tracked_class_presence_fraction": target_presence_fraction,
                "mean_roi_coverage_fraction": mean_roi_coverage,
                "mean_ignored_fraction": mean_ignored_fraction,
                "correction_applied_sample_count": train_correction_samples,
            },
            "seconds": time.time() - epoch_start,
        }
        metrics["epochs"].append(epoch_metrics)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        torch.save({
            "epoch": epoch,
            "head": args.head,
            "model_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_map": class_map,
        }, latest_ckpt)

        if writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/pixel", pixel_accuracy, epoch)
            writer.add_scalar("Precision/mean", mean_precision, epoch)
            writer.add_scalar("Recall/mean", mean_recall, epoch)
            writer.add_scalar("Dice/mean", mean_dice, epoch)
            writer.add_scalar("IoU/mean", mean_iou, epoch)
            writer.add_scalar("IoU/fruit", fruit_iou, epoch)
            writer.add_scalar("IoU/leaf", leaf_iou, epoch)

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} acc={pixel_accuracy:.4f} precision={mean_precision:.4f} recall={mean_recall:.4f} dice={mean_dice:.4f} mean_iou={mean_iou:.4f} "
            f"leaf_iou={leaf_iou:.4f} flower_iou={epoch_metrics['flower_iou']:.4f} "
            f"ripe_iou={epoch_metrics['ripe_fruit_iou']:.4f} unripe_iou={epoch_metrics['unripe_fruit_iou']:.4f} "
            f"small_green_iou={epoch_metrics['small_green_iou']:.4f} large_green_iou={epoch_metrics['large_green_iou']:.4f} detached_iou={epoch_metrics['detached_fruit_iou']:.4f} "
            f"full_fraction={full_frame_fraction:.3f} focus_fraction={focus_fraction:.3f} "
            f"roi_fraction={mean_roi_coverage:.3f} ignored_fraction={mean_ignored_fraction:.3f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "head": args.head,
                "model_state_dict": head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "class_map": class_map,
            }, best_ckpt)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if writer is not None:
        writer.close()

    print(f"latest_checkpoint={latest_ckpt}")
    print(f"best_checkpoint={best_ckpt}")
    print(f"metrics_json={metrics_path}")


if __name__ == "__main__":
    main()


