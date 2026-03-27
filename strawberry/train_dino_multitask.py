#!/usr/bin/env python3
"""
Multitask DINO scaffold for fruit/flower refinement and leaf-sign analysis.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from dino_multitask_dataset import DinoMultitaskDataset, multitask_collate

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--dinov2-model", default="vit_small_patch14_dinov2")
    parser.add_argument("--dinov2-pretrained", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--fruit-loss-weight", type=float, default=1.0)
    parser.add_argument("--leaf-loss-weight", type=float, default=0.25)
    parser.add_argument("--leaf-mode", choices=["embedding_only", "anomaly_scoring_stub", "weak_supervision_stub"], default="embedding_only")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--export-embeddings", action="store_true")
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.isdigit():
        return f"cuda:{device}"
    return device


class DinoMultitaskModel(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        pretrained: bool,
        image_size: int,
        fruit_class_count: int,
        leaf_class_count: int,
        projection_dim: int,
    ) -> None:
        super().__init__()
        if timm is None:
            raise RuntimeError("timm is not installed; cannot build the DINO backbone.")
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
            img_size=image_size,
        )
        feature_dim = int(getattr(self.encoder, "num_features", 0) or 384)
        self.feature_dim = feature_dim
        self.fruit_head = nn.Linear(feature_dim, fruit_class_count) if fruit_class_count > 0 else None
        self.leaf_projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, projection_dim),
        )
        self.leaf_head = nn.Linear(projection_dim, leaf_class_count) if leaf_class_count > 0 else None

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.encoder(images)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        if features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        leaf_projection = self.leaf_projection(features)
        output = {
            "features": features,
            "leaf_projection": leaf_projection,
        }
        if self.fruit_head is not None:
            output["fruit_logits"] = self.fruit_head(features)
        if self.leaf_head is not None:
            output["leaf_logits"] = self.leaf_head(leaf_projection)
        return output


@torch.no_grad()
def evaluate(
    model: DinoMultitaskModel,
    loader: DataLoader,
    device: str,
    leaf_mode: str,
    fruit_loss_weight: float,
    leaf_loss_weight: float,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    batches = 0
    fruit_correct = 0
    fruit_total = 0
    leaf_labeled = 0
    leaf_correct = 0

    for images, task_types, labels, _metadata in loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        batch_losses: List[torch.Tensor] = []

        fruit_indices = [idx for idx, task in enumerate(task_types) if task == "fruit_flower_refinement" and int(labels[idx]) >= 0]
        if fruit_indices and "fruit_logits" in outputs:
            fruit_index_tensor = torch.tensor(fruit_indices, device=device)
            fruit_logits = outputs["fruit_logits"].index_select(0, fruit_index_tensor)
            fruit_targets = labels.index_select(0, fruit_index_tensor)
            fruit_loss = F.cross_entropy(fruit_logits, fruit_targets)
            batch_losses.append(fruit_loss_weight * fruit_loss)
            predictions = fruit_logits.argmax(dim=1)
            fruit_correct += int((predictions == fruit_targets).sum().item())
            fruit_total += int(fruit_targets.numel())

        leaf_indices = [idx for idx, task in enumerate(task_types) if task == "leaf_stress" and int(labels[idx]) >= 0]
        if leaf_mode == "weak_supervision_stub" and leaf_indices and "leaf_logits" in outputs:
            leaf_index_tensor = torch.tensor(leaf_indices, device=device)
            leaf_logits = outputs["leaf_logits"].index_select(0, leaf_index_tensor)
            leaf_targets = labels.index_select(0, leaf_index_tensor)
            leaf_loss = F.cross_entropy(leaf_logits, leaf_targets)
            batch_losses.append(leaf_loss_weight * leaf_loss)
            predictions = leaf_logits.argmax(dim=1)
            leaf_correct += int((predictions == leaf_targets).sum().item())
            leaf_labeled += int(leaf_targets.numel())

        if batch_losses:
            total_loss += float(sum(batch_losses).item())
            batches += 1

    return {
        "loss": total_loss / max(batches, 1),
        "fruit_acc": fruit_correct / max(fruit_total, 1),
        "fruit_count": fruit_total,
        "leaf_acc": leaf_correct / max(leaf_labeled, 1) if leaf_labeled else 0.0,
        "leaf_labeled": leaf_labeled,
    }


def export_embeddings(
    model: DinoMultitaskModel,
    dataset: DinoMultitaskDataset,
    device: str,
    output_path: Path,
) -> None:
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, collate_fn=multitask_collate)
    records: List[Dict[str, object]] = []
    model.eval()
    with torch.no_grad():
        for images, task_types, _labels, metadata in loader:
            images = images.to(device)
            outputs = model(images)
            features = outputs["features"].detach().cpu()
            leaf_projection = outputs["leaf_projection"].detach().cpu()
            for idx, task_type in enumerate(task_types):
                meta = metadata[idx]
                records.append({
                    "roi_id": meta["roi_id"],
                    "task_type": task_type,
                    "split": meta["split"],
                    "class_label": meta.get("class_label", ""),
                    "embedding": features[idx].tolist(),
                    "leaf_projection": leaf_projection[idx].tolist(),
                    "metadata": meta,
                })
    torch.save({
        "manifest": str(dataset.manifest_path),
        "record_count": len(records),
        "records": records,
    }, output_path)


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = DinoMultitaskDataset(
        manifest_path=args.manifest,
        image_size=args.image_size,
        split="train",
        augment=True,
        max_samples=args.max_train_samples,
    )
    val_dataset = DinoMultitaskDataset(
        manifest_path=args.manifest,
        image_size=args.image_size,
        split="val",
        augment=False,
        max_samples=args.max_val_samples,
    )

    fruit_classes = train_dataset.task_to_label_index.get("fruit_flower_refinement", {})
    leaf_classes = train_dataset.task_to_label_index.get("leaf_stress", {})

    model = DinoMultitaskModel(
        encoder_name=args.dinov2_model,
        pretrained=bool(args.dinov2_pretrained),
        image_size=args.image_size,
        fruit_class_count=len(fruit_classes),
        leaf_class_count=len(leaf_classes) if args.leaf_mode == "weak_supervision_stub" else 0,
        projection_dim=args.projection_dim,
    ).to(device)

    if args.freeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("No trainable parameters remain after applying freeze settings.")
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr, weight_decay=args.weight_decay)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=multitask_collate)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=multitask_collate)

    metrics: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    latest_checkpoint = args.output_dir / "dino_multitask_latest.pt"
    best_checkpoint = args.output_dir / "dino_multitask_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0
        fruit_correct = 0
        fruit_total = 0
        leaf_labeled = 0
        leaf_correct = 0

        for images, task_types, labels, _metadata in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            batch_losses: List[torch.Tensor] = []

            fruit_indices = [idx for idx, task in enumerate(task_types) if task == "fruit_flower_refinement" and int(labels[idx]) >= 0]
            if fruit_indices and "fruit_logits" in outputs:
                fruit_index_tensor = torch.tensor(fruit_indices, device=device)
                fruit_logits = outputs["fruit_logits"].index_select(0, fruit_index_tensor)
                fruit_targets = labels.index_select(0, fruit_index_tensor)
                fruit_loss = F.cross_entropy(fruit_logits, fruit_targets)
                batch_losses.append(args.fruit_loss_weight * fruit_loss)
                predictions = fruit_logits.argmax(dim=1)
                fruit_correct += int((predictions == fruit_targets).sum().item())
                fruit_total += int(fruit_targets.numel())

            leaf_indices = [idx for idx, task in enumerate(task_types) if task == "leaf_stress" and int(labels[idx]) >= 0]
            if args.leaf_mode == "weak_supervision_stub" and leaf_indices and "leaf_logits" in outputs:
                leaf_index_tensor = torch.tensor(leaf_indices, device=device)
                leaf_logits = outputs["leaf_logits"].index_select(0, leaf_index_tensor)
                leaf_targets = labels.index_select(0, leaf_index_tensor)
                leaf_loss = F.cross_entropy(leaf_logits, leaf_targets)
                batch_losses.append(args.leaf_loss_weight * leaf_loss)
                predictions = leaf_logits.argmax(dim=1)
                leaf_correct += int((predictions == leaf_targets).sum().item())
                leaf_labeled += int(leaf_targets.numel())

            if not batch_losses:
                continue

            loss = sum(batch_losses)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            epoch_batches += 1

        train_metrics = {
            "train_loss": epoch_loss / max(epoch_batches, 1),
            "train_fruit_acc": fruit_correct / max(fruit_total, 1),
            "train_fruit_count": fruit_total,
            "train_leaf_acc": leaf_correct / max(leaf_labeled, 1) if leaf_labeled else 0.0,
            "train_leaf_labeled": leaf_labeled,
        }
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            leaf_mode=args.leaf_mode,
            fruit_loss_weight=args.fruit_loss_weight,
            leaf_loss_weight=args.leaf_loss_weight,
        )
        epoch_metrics = {"epoch": epoch, **train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
        metrics.append(epoch_metrics)
        print(json.dumps(epoch_metrics))

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "fruit_classes": fruit_classes,
            "leaf_classes": leaf_classes,
            "config": vars(args),
        }, latest_checkpoint)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "fruit_classes": fruit_classes,
                "leaf_classes": leaf_classes,
                "config": vars(args),
            }, best_checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    embeddings_path = args.output_dir / "dino_multitask_embeddings.pt"
    if args.export_embeddings:
        combined_dataset = DinoMultitaskDataset(
            manifest_path=args.manifest,
            image_size=args.image_size,
            augment=False,
        )
        export_embeddings(model=model, dataset=combined_dataset, device=device, output_path=embeddings_path)

    metrics_json = args.output_dir / "dino_multitask_metrics.json"
    summary = {
        "manifest": str(args.manifest),
        "device": device,
        "epochs_requested": args.epochs,
        "epochs_completed": len(metrics),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "fruit_classes": fruit_classes,
        "leaf_classes": leaf_classes,
        "leaf_mode": args.leaf_mode,
        "train_task_counts": train_dataset.task_counts(),
        "train_task_label_counts": train_dataset.task_label_counts(),
        "train_filter_summary": train_dataset.filter_summary,
        "val_task_counts": val_dataset.task_counts(),
        "val_task_label_counts": val_dataset.task_label_counts(),
        "val_filter_summary": val_dataset.filter_summary,
        "metrics": metrics,
        "latest_checkpoint": str(latest_checkpoint),
        "best_checkpoint": str(best_checkpoint),
        "embeddings_path": str(embeddings_path) if args.export_embeddings else "",
        "notes": [
            "fruit_flower_refinement uses supervised classification when labels are present",
            "leaf_stress starts as embedding/anomaly infrastructure unless weak labels are explicitly provided",
        ],
    }
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"latest_checkpoint={latest_checkpoint}")
    print(f"best_checkpoint={best_checkpoint}")
    print(f"metrics_json={metrics_json}")
    if args.export_embeddings:
        print(f"embeddings_path={embeddings_path}")


if __name__ == "__main__":
    main()
