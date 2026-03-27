"""Train and export linear classifier heads over DINOv2 embeddings."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise RuntimeError("PyTorch is required to train classifier heads.") from exc

from level_c_app.classify.dinov2_embed import LocalDINOv2Embedder, DINOv2Config
from level_c_app.classify.features import compute_visual_findings
from level_c_app.classify.score import CROP_LABELS, SYMPTOM_BUCKETS


@dataclass
class Sample:
    image_path: Path
    crop_label: str
    symptom_label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train crop and symptom classifier heads for level_c_app.")
    parser.add_argument("--manifest", required=True, help="CSV with columns: image_path,crop_label,symptom_label")
    parser.add_argument("--crop-out", required=True, help="Output path for crop head .pt")
    parser.add_argument("--symptom-out", required=True, help="Output path for symptom head .pt")
    parser.add_argument("--dinov2-repo-path", default="/mnt/d/dinov2")
    parser.add_argument("--dinov2-model-name", default="dinov2_vitb14")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--use-features", action="store_true", help="Append handcrafted findings to DINO embeddings.")
    return parser.parse_args()


def load_manifest(path: Path) -> list[Sample]:
    samples: list[Sample] = []
    with path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        required = {"image_path", "crop_label", "symptom_label"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"Manifest must include columns: {sorted(required)}")
        for row in reader:
            samples.append(
                Sample(
                    image_path=Path(row["image_path"]),
                    crop_label=row["crop_label"].strip().lower(),
                    symptom_label=row["symptom_label"].strip().lower(),
                )
            )
    if not samples:
        raise ValueError("Manifest is empty.")
    return samples


def validate_labels(samples: Iterable[Sample]) -> None:
    for sample in samples:
        if sample.crop_label not in CROP_LABELS:
            raise ValueError(f"Unsupported crop label: {sample.crop_label}")
        if sample.symptom_label not in SYMPTOM_BUCKETS:
            raise ValueError(f"Unsupported symptom label: {sample.symptom_label}")


def extract_embeddings(samples: list[Sample], embedder: LocalDINOv2Embedder, use_features: bool) -> np.ndarray:
    vectors: list[np.ndarray] = []
    for sample in samples:
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {sample.image_path}")
        embedding = embedder.embed(image)
        if use_features:
            mask = np.ones(image.shape[:2], dtype=bool)
            findings = compute_visual_findings(image, mask)
            feature_vector = np.array(
                [
                    findings.yellow_ratio,
                    findings.brown_ratio,
                    float(findings.spot_count),
                    findings.edge_burn_score,
                    findings.texture_anomaly_score,
                    findings.green_uniformity_score,
                ],
                dtype=np.float32,
            )
            embedding = np.concatenate([embedding, feature_vector], axis=0)
        vectors.append(embedding.astype(np.float32))
    return np.stack(vectors, axis=0)


def train_linear_head(
    features: np.ndarray,
    labels: list[str],
    label_space: list[str],
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> dict[str, torch.Tensor | list[str]]:
    x = torch.tensor(features, dtype=torch.float32, device=device)
    y = torch.tensor([label_space.index(label) for label in labels], dtype=torch.long, device=device)
    model = torch.nn.Linear(x.shape[1], len(label_space), bias=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    for _epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

    model.eval()
    return {
        "weight": model.weight.detach().cpu(),
        "bias": model.bias.detach().cpu(),
        "labels": label_space,
    }


def save_head(payload: dict[str, torch.Tensor | list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    crop_out = Path(args.crop_out).resolve()
    symptom_out = Path(args.symptom_out).resolve()

    samples = load_manifest(manifest_path)
    validate_labels(samples)

    embedder = LocalDINOv2Embedder(
        DINOv2Config(
            backend="dinov2",
            repo_path=args.dinov2_repo_path,
            model_name=args.dinov2_model_name,
            device=args.device,
            allow_mock_fallback=False,
        )
    )
    features = extract_embeddings(samples, embedder, use_features=args.use_features)
    crop_head = train_linear_head(
        features=features,
        labels=[sample.crop_label for sample in samples],
        label_space=CROP_LABELS,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    symptom_head = train_linear_head(
        features=features,
        labels=[sample.symptom_label for sample in samples],
        label_space=SYMPTOM_BUCKETS,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    save_head(crop_head, crop_out)
    save_head(symptom_head, symptom_out)
    print(f"Saved crop head to {crop_out}")
    print(f"Saved symptom head to {symptom_out}")


if __name__ == "__main__":
    main()
