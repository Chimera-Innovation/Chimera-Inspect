#!/usr/bin/env python3
"""
Leaf-sign DINO scaffold for embeddings, anomaly readiness, and optional weak supervision.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None


VALID_SUFFIXES = {".csv", ".json", ".jsonl"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=["embedding_only", "anomaly_stub", "weak_supervision_stub"], default="embedding_only")
    parser.add_argument("--crop-field", default="context_crop_path")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--dinov2-model", default="vit_small_patch14_dinov2")
    parser.add_argument("--dinov2-pretrained", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-all-samples", type=int, default=None)
    return parser


def load_rows(path: Path) -> List[Dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix not in VALID_SUFFIXES:
        raise ValueError(f"Unsupported manifest suffix: {path}")
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected list in {path}")
        return [dict(row) for row in data]
    if suffix == ".jsonl":
        rows: List[Dict[str, object]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def parse_metadata(value: object) -> Dict[str, object]:
    if value in (None, ""):
        return {}
    if isinstance(value, dict):
        return dict(value)
    return json.loads(str(value))


def normalize_rows(
    manifest_path: Path,
    crop_field: str,
    split: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    rows = load_rows(manifest_path)
    summary = {
        "input_rows": len(rows),
        "kept_rows": 0,
        "skipped_split": 0,
        "skipped_missing_crop": 0,
    }
    normalized: List[Dict[str, object]] = []
    for row in rows:
        row_split = str(row.get("split") or "train").strip() or "train"
        if split and row_split != split:
            summary["skipped_split"] += 1
            continue
        crop_path = str(row.get(crop_field) or "").strip()
        if not crop_path or not Path(crop_path).exists():
            summary["skipped_missing_crop"] += 1
            continue
        normalized.append({
            "roi_id": str(row.get("roi_id") or ""),
            "split": row_split,
            "class_label": str(row.get("class_label") or "").strip(),
            "crop_path": crop_path,
            "metadata_json": parse_metadata(row.get("metadata_json")),
            "source_branch": str(row.get("source_branch") or ""),
            "task_type": str(row.get("task_type") or "leaf_sign"),
            "patch_manifest_path": str(row.get("patch_manifest_path") or ""),
            "feature_row_path": str(row.get("feature_row_path") or ""),
            "source_image": str(row.get("source_image") or ""),
        })
        summary["kept_rows"] += 1
        if max_samples is not None and len(normalized) >= max_samples:
            break
    return normalized, summary


def build_label_to_index(rows: List[Dict[str, object]]) -> Dict[str, int]:
    labels = sorted({row["class_label"] for row in rows if row.get("class_label")})
    return {label: index for index, label in enumerate(labels)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    lowered = str(device).strip().lower()
    if lowered == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if lowered.isdigit():
        return f"cuda:{lowered}"
    return device


def pil_to_tensor(image_path: str, image_size: int) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    image = image.resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class LeafSignDataset(Dataset):
    def __init__(self, rows: List[Dict[str, object]], image_size: int, label_to_index: Dict[str, int]) -> None:
        self.rows = rows
        self.image_size = image_size
        self.label_to_index = label_to_index

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = pil_to_tensor(row["crop_path"], self.image_size)
        label = self.label_to_index.get(row["class_label"], -1)
        return image, label, row


class StubEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.num_features = 64

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images).flatten(1)


class LeafSignModel(nn.Module):
    def __init__(self, encoder: nn.Module, feature_dim: int, projection_dim: int, class_count: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, projection_dim),
        )
        self.classifier = nn.Linear(projection_dim, class_count) if class_count > 1 else None

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.encoder(images)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        if features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        embedding = self.projection(features)
        output = {
            "features": features,
            "embedding": F.normalize(embedding, dim=1),
        }
        if self.classifier is not None:
            output["logits"] = self.classifier(embedding)
        return output


def build_model(args: argparse.Namespace, class_count: int) -> Tuple[LeafSignModel, str, bool]:
    feature_mode = "dinov2_stub"
    encoder_trainable = args.mode == "weak_supervision_stub"
    encoder: nn.Module
    feature_dim: int
    if timm is not None:
        try:
            encoder = timm.create_model(
                args.dinov2_model,
                pretrained=bool(args.dinov2_pretrained),
                num_classes=0,
                global_pool="avg",
                img_size=args.image_size,
            )
            feature_dim = int(getattr(encoder, "num_features", 0) or 384)
            feature_mode = "dinov2_timm"
            encoder_trainable = False
        except Exception:
            encoder = StubEncoder()
            feature_dim = int(getattr(encoder, "num_features", 64))
            feature_mode = "dinov2_stub"
    else:
        encoder = StubEncoder()
        feature_dim = int(getattr(encoder, "num_features", 64))

    model = LeafSignModel(encoder=encoder, feature_dim=feature_dim, projection_dim=args.projection_dim, class_count=class_count)
    if not encoder_trainable:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    return model, feature_mode, encoder_trainable


def collate(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    rows = [item[2] for item in batch]
    return images, labels, rows


@torch.no_grad()
def export_embeddings(model: LeafSignModel, rows: List[Dict[str, object]], image_size: int, label_to_index: Dict[str, int], device: str) -> List[Dict[str, object]]:
    dataset = LeafSignDataset(rows, image_size=image_size, label_to_index=label_to_index)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate)
    records: List[Dict[str, object]] = []
    model.eval()
    for images, _labels, batch_rows in loader:
        images = images.to(device)
        outputs = model(images)
        embeddings = outputs["embedding"].detach().cpu()
        for index, row in enumerate(batch_rows):
            records.append({
                "roi_id": row["roi_id"],
                "split": row["split"],
                "class_label": row.get("class_label", ""),
                "embedding": embeddings[index].tolist(),
                "metadata": row,
            })
    return records


def evaluate_classifier(model: LeafSignModel, loader: DataLoader, device: str) -> Dict[str, float]:
    if model.classifier is None:
        return {"loss": 0.0, "accuracy": 0.0, "labeled_count": 0}
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    steps = 0
    with torch.no_grad():
        for images, labels, _rows in loader:
            labeled = labels >= 0
            if not bool(labeled.any()):
                continue
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            logits = outputs["logits"][labeled]
            targets = labels[labeled]
            loss = F.cross_entropy(logits, targets)
            total_loss += float(loss.item())
            predictions = logits.argmax(dim=1)
            correct += int((predictions == targets).sum().item())
            total += int(targets.numel())
            steps += 1
    return {
        "loss": total_loss / max(steps, 1),
        "accuracy": correct / max(total, 1) if total else 0.0,
        "labeled_count": total,
    }


def compute_anomaly_scores(records: List[Dict[str, object]], k: int = 5) -> List[Dict[str, object]]:
    if len(records) < 2:
        return []
    vectors = torch.tensor([row["embedding"] for row in records], dtype=torch.float32)
    centroid = vectors.mean(dim=0, keepdim=True)
    centroid_dist = torch.cdist(vectors, centroid, p=2).squeeze(1)
    neighbor_k = min(k + 1, vectors.shape[0])
    pairwise = torch.cdist(vectors, vectors, p=2)
    values, indices = torch.topk(pairwise, k=neighbor_k, largest=False, dim=1)
    scores: List[Dict[str, object]] = []
    for row_index, record in enumerate(records):
        neighbor_items = []
        neighbor_values = []
        for rank in range(1, neighbor_k):
            neighbor_index = int(indices[row_index, rank].item())
            distance = float(values[row_index, rank].item())
            neighbor_values.append(distance)
            neighbor_record = records[neighbor_index]
            neighbor_items.append({
                "roi_id": neighbor_record["roi_id"],
                "distance": distance,
                "class_label": neighbor_record.get("class_label", ""),
            })
        knn_distance = float(sum(neighbor_values) / max(len(neighbor_values), 1))
        anomaly_score = float((knn_distance + float(centroid_dist[row_index].item())) * 0.5)
        scores.append({
            "roi_id": record["roi_id"],
            "split": record["split"],
            "class_label": record.get("class_label", ""),
            "anomaly_score": anomaly_score,
            "centroid_distance": float(centroid_dist[row_index].item()),
            "knn_distance": knn_distance,
            "nearest_neighbors": neighbor_items,
            "metadata": record.get("metadata", {}),
        })
    scores.sort(key=lambda row: row["anomaly_score"], reverse=True)
    return scores


def label_counts(rows: List[Dict[str, object]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        label = row.get("class_label") or "_unlabeled"
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows, all_summary = normalize_rows(args.manifest, args.crop_field, split=None, max_samples=args.max_all_samples)
    train_rows, train_summary = normalize_rows(args.manifest, args.crop_field, split="train", max_samples=args.max_train_samples)
    val_rows, val_summary = normalize_rows(args.manifest, args.crop_field, split="val", max_samples=args.max_val_samples)

    label_to_index = build_label_to_index(all_rows)
    train_dataset = LeafSignDataset(train_rows, image_size=args.image_size, label_to_index=label_to_index)
    val_dataset = LeafSignDataset(val_rows, image_size=args.image_size, label_to_index=label_to_index)
    model, feature_mode, encoder_trainable = build_model(args, class_count=len(label_to_index))
    model = model.to(device)

    print(json.dumps({
        "manifest": str(args.manifest),
        "output_dir": str(args.output_dir),
        "device": device,
        "mode": args.mode,
        "crop_field": args.crop_field,
        "image_size": args.image_size,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "embedding_count_planned": len(all_rows),
        "label_to_index": label_to_index,
        "feature_mode": feature_mode,
        "encoder_trainable": encoder_trainable,
        "filter_summary": {
            "all": all_summary,
            "train": train_summary,
            "val": val_summary,
        },
    }, indent=2), flush=True)

    training_metrics: List[Dict[str, float]] = []
    training_status = "not_requested"
    latest_checkpoint = args.output_dir / "leaf_sign_model_latest.pt"
    best_checkpoint = args.output_dir / "leaf_sign_model_best.pt"

    if args.mode == "weak_supervision_stub":
        labeled_train = sum(1 for row in train_rows if row.get("class_label") in label_to_index)
        labeled_val = sum(1 for row in val_rows if row.get("class_label") in label_to_index)
        if len(label_to_index) < 2:
            training_status = "skipped_insufficient_label_classes"
        elif labeled_train == 0 or labeled_val == 0:
            training_status = "skipped_missing_labeled_split"
        elif model.classifier is None:
            training_status = "skipped_missing_classifier"
        else:
            training_status = "trained"
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
            optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
            best_val_loss = float("inf")
            for epoch in range(1, args.epochs + 1):
                model.train()
                total_loss = 0.0
                steps = 0
                for images, labels, _rows in train_loader:
                    labeled = labels >= 0
                    if not bool(labeled.any()):
                        continue
                    images = images.to(device)
                    labels = labels.to(device)
                    outputs = model(images)
                    logits = outputs["logits"][labeled]
                    targets = labels[labeled]
                    loss = F.cross_entropy(logits, targets)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.item())
                    steps += 1
                train_loss = total_loss / max(steps, 1)
                val_metrics = evaluate_classifier(model, val_loader, device)
                epoch_metrics = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": float(val_metrics["loss"]),
                    "val_accuracy": float(val_metrics["accuracy"]),
                    "val_labeled_count": float(val_metrics["labeled_count"]),
                }
                training_metrics.append(epoch_metrics)
                print(json.dumps(epoch_metrics), flush=True)
                torch.save({
                    "model_state": model.state_dict(),
                    "label_to_index": label_to_index,
                    "feature_mode": feature_mode,
                }, latest_checkpoint)
                if epoch_metrics["val_loss"] < best_val_loss:
                    best_val_loss = epoch_metrics["val_loss"]
                    torch.save({
                        "model_state": model.state_dict(),
                        "label_to_index": label_to_index,
                        "feature_mode": feature_mode,
                    }, best_checkpoint)

    embedding_records = export_embeddings(model, all_rows, image_size=args.image_size, label_to_index=label_to_index, device=device)
    embeddings_path = args.output_dir / "leaf_sign_embeddings.pt"
    torch.save({
        "manifest": str(args.manifest),
        "mode": args.mode,
        "feature_mode": feature_mode,
        "record_count": len(embedding_records),
        "records": embedding_records,
    }, embeddings_path)

    anomaly_scores: List[Dict[str, object]] = []
    anomaly_path = args.output_dir / "leaf_sign_anomaly_scores.json"
    if args.mode in {"anomaly_stub", "embedding_only", "weak_supervision_stub"}:
        anomaly_scores = compute_anomaly_scores(embedding_records)
        anomaly_path.write_text(json.dumps(anomaly_scores, indent=2), encoding="utf-8")

    metrics_path = args.output_dir / "leaf_sign_training_metrics.json"
    metrics_path.write_text(json.dumps(training_metrics, indent=2), encoding="utf-8")
    summary_path = args.output_dir / "leaf_sign_summary.json"
    summary = {
        "manifest": str(args.manifest),
        "output_dir": str(args.output_dir),
        "mode": args.mode,
        "feature_mode": feature_mode,
        "device": device,
        "crop_field": args.crop_field,
        "embedding_count": len(embedding_records),
        "nearest_neighbor_readiness": len(embedding_records) >= 2,
        "anomaly_score_readiness": len(embedding_records) >= 3,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_label_counts": label_counts(train_rows),
        "val_label_counts": label_counts(val_rows),
        "filter_summary": {
            "all": all_summary,
            "train": train_summary,
            "val": val_summary,
        },
        "training_status": training_status,
        "embeddings_path": str(embeddings_path),
        "anomaly_scores_path": str(anomaly_path),
        "metrics_path": str(metrics_path),
        "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint.exists() else "",
        "best_checkpoint": str(best_checkpoint) if best_checkpoint.exists() else "",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"embeddings_path={embeddings_path}")
    print(f"metrics_path={metrics_path}")
    print(f"summary_path={summary_path}")


if __name__ == "__main__":
    main()
