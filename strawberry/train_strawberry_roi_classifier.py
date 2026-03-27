#!/usr/bin/env python3
"""
Train a strawberry fruit ROI classifier on extracted crop manifests.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from strawberry_roi_dataset import StrawberryRoiDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device_arg: str) -> torch.device:
    lowered = str(device_arg).strip().lower()
    if lowered == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if lowered.isdigit():
        return torch.device(f"cuda:{lowered}")
    return torch.device(device_arg)


def stratified_split(labels: Sequence[int], val_fraction: float, seed: int) -> Tuple[List[int], List[int]]:
    train_indices: List[int] = []
    val_indices: List[int] = []
    grouped: Dict[int, List[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        grouped[int(label)].append(index)
    rng = random.Random(seed)
    for label in sorted(grouped.keys()):
        indices = grouped[label]
        rng.shuffle(indices)
        if len(indices) == 1:
            train_indices.extend(indices)
            continue
        val_count = max(1, int(round(len(indices) * val_fraction)))
        if val_count >= len(indices):
            val_count = len(indices) - 1
        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def limit_indices(labels: Sequence[int], indices: Sequence[int], max_samples: int | None, seed: int) -> List[int]:
    indices = list(indices)
    if max_samples is None or len(indices) <= max_samples:
        return indices
    rng = random.Random(seed)
    grouped: Dict[int, List[int]] = defaultdict(list)
    for index in indices:
        grouped[int(labels[index])].append(index)
    selected: List[int] = []
    class_keys = sorted(grouped.keys())
    for class_key in class_keys:
        rng.shuffle(grouped[class_key])
    while len(selected) < max_samples:
        made_progress = False
        for class_key in class_keys:
            bucket = grouped[class_key]
            if not bucket:
                continue
            selected.append(bucket.pop())
            made_progress = True
            if len(selected) >= max_samples:
                break
        if not made_progress:
            break
    rng.shuffle(selected)
    return selected


def subset_class_counts(dataset: StrawberryRoiDataset, indices: Sequence[int]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for index in indices:
        counts[dataset.records[index].class_name] += 1
    return dict(sorted(counts.items()))


class SimpleCnnClassifier(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class EmbeddingMlpClassifier(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def create_dinov2_backbone(model_name: str, pretrained: bool, image_size: int | None = None) -> nn.Module:
    kwargs = {"pretrained": pretrained, "num_classes": 0, "global_pool": "avg"}
    if image_size is not None:
        kwargs["img_size"] = image_size
    return timm.create_model(model_name, **kwargs)


def extract_embeddings(
    dataset: Dataset,
    backbone: nn.Module,
    device: torch.device,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    backbone.eval()
    embedding_chunks: List[torch.Tensor] = []
    label_chunks: List[torch.Tensor] = []
    with torch.no_grad():
        for images, labels, _metadata in loader:
            images = images.to(device)
            embeddings = backbone(images)
            embedding_chunks.append(embeddings.cpu())
            label_chunks.append(labels.cpu())
    return torch.cat(embedding_chunks, dim=0), torch.cat(label_chunks, dim=0)


def confusion_matrix(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> List[List[int]]:
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for truth, pred in zip(labels.view(-1), preds.view(-1)):
        matrix[int(truth), int(pred)] += 1
    return matrix.tolist()


def metrics_from_confusion(matrix: List[List[int]], class_names: Sequence[str]) -> Dict[str, object]:
    num_classes = len(class_names)
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(num_classes))
    per_class_precision: Dict[str, float] = {}
    per_class_recall: Dict[str, float] = {}
    for class_index, class_name in enumerate(class_names):
        tp = matrix[class_index][class_index]
        fp = sum(matrix[row][class_index] for row in range(num_classes) if row != class_index)
        fn = sum(matrix[class_index][col] for col in range(num_classes) if col != class_index)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        per_class_precision[class_name] = precision
        per_class_recall[class_name] = recall
    macro_precision = sum(per_class_precision.values()) / max(1, num_classes)
    macro_recall = sum(per_class_recall.values()) / max(1, num_classes)
    return {
        "accuracy": float(correct / total) if total > 0 else 0.0,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "confusion_matrix": matrix,
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_preds: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    for batch in loader:
        if len(batch) == 3:
            inputs, labels, _metadata = batch
        else:
            inputs, labels = batch
        inputs = inputs.to(device)
        labels = labels.to(device)
        logits = model(inputs)
        loss = criterion(logits, labels)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * inputs.size(0)
        all_preds.append(torch.argmax(logits.detach(), dim=1).cpu())
        all_labels.append(labels.detach().cpu())
    dataset_size = max(1, len(loader.dataset))
    return total_loss / dataset_size, torch.cat(all_preds), torch.cat(all_labels)


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--crop-field", default="context_crop_path")
    parser.add_argument("--min-area", type=int, default=0)
    parser.add_argument("--max-bbox-coverage", type=float, default=1.0)
    parser.add_argument("--max-context-coverage", type=float, default=1.0)
    parser.add_argument("--feature-mode", choices=["cnn", "dinov2_stub"], default="cnn")
    parser.add_argument("--dinov2-model", default="vit_small_patch14_dinov2")
    parser.add_argument("--dinov2-pretrained", action="store_true")
    parser.add_argument("--embedding-cache", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    train_dataset = StrawberryRoiDataset(
        manifest_path=args.roi_manifest,
        image_size=args.image_size,
        crop_field=args.crop_field,
        augment=True,
        min_area=args.min_area,
        max_bbox_coverage=args.max_bbox_coverage,
        max_context_coverage=args.max_context_coverage,
    )
    eval_dataset = StrawberryRoiDataset(
        manifest_path=args.roi_manifest,
        image_size=args.image_size,
        crop_field=args.crop_field,
        augment=False,
        min_area=args.min_area,
        max_bbox_coverage=args.max_bbox_coverage,
        max_context_coverage=args.max_context_coverage,
    )
    if len(train_dataset) == 0:
        raise ValueError(f"No ROI samples found in {args.roi_manifest}")

    labels = [train_dataset.class_to_index[record.class_name] for record in train_dataset.records]
    train_indices, val_indices = stratified_split(labels, args.val_fraction, args.seed)
    train_indices = limit_indices(labels, train_indices, args.max_train_samples, args.seed)
    val_indices = limit_indices(labels, val_indices, args.max_val_samples, args.seed + 1)
    if not val_indices:
        val_indices = train_indices[: max(1, min(4, len(train_indices)))]

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(eval_dataset, val_indices)

    print(json.dumps({
        "train_count": len(train_subset),
        "val_count": len(val_subset),
        "train_class_counts": subset_class_counts(train_dataset, train_indices),
        "val_class_counts": subset_class_counts(eval_dataset, val_indices),
        "feature_mode": args.feature_mode,
        "filter_summary": train_dataset.filter_summary,
    }, indent=2))

    if args.feature_mode == "cnn":
        model = SimpleCnnClassifier(num_classes=len(train_dataset.class_names)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss()
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    else:
        try:
            backbone = create_dinov2_backbone(args.dinov2_model, pretrained=args.dinov2_pretrained, image_size=args.image_size).to(device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create DINOv2 stub backbone '{args.dinov2_model}'. "
                "Use --feature-mode cnn for the CPU smoke run, or retry with locally available weights."
            ) from exc
        for parameter in backbone.parameters():
            parameter.requires_grad = False

        train_embeddings, train_labels = extract_embeddings(train_subset, backbone, device, args.batch_size)
        val_embeddings, val_labels = extract_embeddings(val_subset, backbone, device, args.batch_size)
        if args.embedding_cache is not None:
            args.embedding_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "train_embeddings": train_embeddings,
                "train_labels": train_labels,
                "val_embeddings": val_embeddings,
                "val_labels": val_labels,
                "class_names": train_dataset.class_names,
                "model_name": args.dinov2_model,
                "pretrained": bool(args.dinov2_pretrained),
            }, args.embedding_cache)
        embedding_dim = int(train_embeddings.shape[1])
        model = EmbeddingMlpClassifier(embedding_dim=embedding_dim, num_classes=len(train_dataset.class_names)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss()
        train_loader = DataLoader(TensorDataset(train_embeddings, train_labels), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_embeddings, val_labels), batch_size=args.batch_size, shuffle=False)

    latest_path = args.output_dir / "strawberry_roi_classifier_latest.pt"
    best_path = args.output_dir / "strawberry_roi_classifier_best.pt"
    metrics_path = args.output_dir / "training_metrics.json"

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: List[Dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, _train_preds, _train_labels = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_preds, val_labels = run_epoch(model, val_loader, criterion, None, device)
        val_matrix = confusion_matrix(val_preds, val_labels, len(train_dataset.class_names))
        val_metrics = metrics_from_confusion(val_matrix, train_dataset.class_names)

        epoch_payload: Dict[str, object] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "accuracy": val_metrics["accuracy"],
            "macro_precision": val_metrics["macro_precision"],
            "macro_recall": val_metrics["macro_recall"],
            "per_class_precision": val_metrics["per_class_precision"],
            "per_class_recall": val_metrics["per_class_recall"],
            "confusion_matrix": val_metrics["confusion_matrix"],
            "seconds": time.time() - start_time,
        }
        history.append(epoch_payload)

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"acc={val_metrics['accuracy']:.4f} precision={val_metrics['macro_precision']:.4f} "
            f"recall={val_metrics['macro_recall']:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "class_names": train_dataset.class_names,
            "feature_mode": args.feature_mode,
        "filter_summary": train_dataset.filter_summary,
            "config": vars(args),
        }
        torch.save(checkpoint, latest_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1

        save_json(metrics_path, {
            "config": vars(args),
            "class_names": train_dataset.class_names,
            "dataset_summary": {
                "train_count": len(train_subset),
                "val_count": len(val_subset),
                "train_class_counts": subset_class_counts(train_dataset, train_indices),
                "val_class_counts": subset_class_counts(eval_dataset, val_indices),
                "filter_summary": train_dataset.filter_summary,
                "filters": {
                    "min_area": args.min_area,
                    "max_bbox_coverage": args.max_bbox_coverage,
                    "max_context_coverage": args.max_context_coverage,
                },
            },
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "epochs": history,
        })

        if epochs_without_improvement >= args.patience:
            print(f"early_stopping_epoch={epoch}")
            break

    print(f"latest_checkpoint={latest_path}")
    print(f"best_checkpoint={best_path}")
    print(f"metrics_json={metrics_path}")


if __name__ == "__main__":
    main()


