"""Configurable region scoring with learned head support plus heuristic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Protocol

import numpy as np

from level_c_app.api.schemas import Prediction, VisualFindings

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency path
    torch = None

CROP_LABELS = ["strawberry", "blackberry", "lettuce", "unknown"]
SYMPTOM_BUCKETS = [
    "healthy",
    "chlorosis",
    "necrosis_or_burn",
    "spotting",
    "mildew_like",
    "wilt_or_deformation",
    "unknown",
]


class RegionScorer(Protocol):
    """Interface for crop and symptom prediction backends."""

    def predict_crop(self, embedding: np.ndarray, findings: VisualFindings, crop_hint: str | None) -> Prediction:
        """Predict crop label and confidence."""

    def predict_symptom(self, embedding: np.ndarray, findings: VisualFindings) -> Prediction:
        """Predict symptom label and confidence."""


@dataclass
class ClassifierConfig:
    """Configuration for learned classifier heads."""

    backend: str = "heuristic"
    crop_head_path: str | None = None
    symptom_head_path: str | None = None
    device: str = "cpu"
    crop_hint_logit_bias: float = 0.0
    allow_mock_fallback: bool = True


class HeuristicRegionScorer:
    """Heuristic fallback scorer used before learned heads are available."""

    def predict_crop(self, embedding: np.ndarray, findings: VisualFindings, crop_hint: str | None) -> Prediction:
        hint = (crop_hint or "").strip().lower()
        if hint in CROP_LABELS:
            return Prediction(label=hint, confidence=0.88)

        green_signal = findings.green_uniformity_score
        texture_signal = findings.texture_anomaly_score
        ndvi_signal = findings.synthetic_ndvi_score
        index = int((float(np.sum(embedding[:4])) * 1000) % 3)
        label = CROP_LABELS[index]
        confidence = float(max(0.45, min(0.82, 0.53 + green_signal * 0.18 + ndvi_signal * 0.12 - texture_signal * 0.1)))
        return Prediction(label=label, confidence=confidence)

    def predict_symptom(self, embedding: np.ndarray, findings: VisualFindings) -> Prediction:
        if findings.synthetic_ndvi_score < 0.06 and findings.yellow_ratio > 0.16:
            return Prediction(label="chlorosis", confidence=min(0.95, 0.62 + findings.yellow_ratio))
        if findings.yellow_ratio > 0.24:
            return Prediction(label="chlorosis", confidence=min(0.95, 0.60 + findings.yellow_ratio))
        if findings.brown_ratio > 0.18 or findings.edge_burn_score > 0.40:
            return Prediction(
                label="necrosis_or_burn",
                confidence=min(0.94, 0.58 + max(findings.brown_ratio, findings.edge_burn_score)),
            )
        if findings.spot_count >= 3:
            return Prediction(label="spotting", confidence=min(0.90, 0.55 + findings.spot_count / 20.0))
        if findings.texture_anomaly_score > 0.70 and findings.green_uniformity_score < 0.35:
            return Prediction(label="mildew_like", confidence=0.67)
        if findings.synthetic_ndvi_score < 0.04 and findings.green_uniformity_score < 0.35:
            return Prediction(label="wilt_or_deformation", confidence=0.64)
        if findings.green_uniformity_score < 0.25:
            return Prediction(label="wilt_or_deformation", confidence=0.61)
        if findings.synthetic_ndvi_score > 0.18 and findings.green_uniformity_score > 0.60 and findings.yellow_ratio < 0.10 and findings.brown_ratio < 0.08:
            return Prediction(label="healthy", confidence=0.74)
        return Prediction(label="unknown", confidence=0.40)


class TorchHeadRegionScorer:
    """Real scorer using learned linear heads over DINOv2 embeddings."""

    def __init__(self, config: ClassifierConfig) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for learned classifier heads.")
        self.config = config
        self.device = torch.device(config.device)
        self.crop_head = self._load_head(config.crop_head_path, CROP_LABELS, "crop")
        self.symptom_head = self._load_head(config.symptom_head_path, SYMPTOM_BUCKETS, "symptom")

    def _load_head(self, head_path: str | None, default_labels: list[str], head_name: str) -> Dict[str, Any]:
        if not head_path:
            raise FileNotFoundError(f"{head_name} head path is not configured.")
        path = Path(head_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"{head_name} head not found: {path}")
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict) or "weight" not in payload:
            raise RuntimeError(f"{head_name} head file must contain at least a weight tensor.")
        weight = torch.as_tensor(payload["weight"], dtype=torch.float32, device=self.device)
        bias = payload.get("bias")
        if bias is None:
            bias = torch.zeros(weight.shape[0], dtype=torch.float32, device=self.device)
        else:
            bias = torch.as_tensor(bias, dtype=torch.float32, device=self.device)
        labels = list(payload.get("labels", default_labels))
        return {"weight": weight, "bias": bias, "labels": labels}

    def predict_crop(self, embedding: np.ndarray, findings: VisualFindings, crop_hint: str | None) -> Prediction:
        logits = self._logits_for_head(embedding, self.crop_head)
        hint = (crop_hint or "").strip().lower()
        if hint and hint in self.crop_head["labels"]:
            hint_index = self.crop_head["labels"].index(hint)
            logits[hint_index] += float(self.config.crop_hint_logit_bias)
        return self._prediction_from_logits(logits, self.crop_head["labels"])

    def predict_symptom(self, embedding: np.ndarray, findings: VisualFindings) -> Prediction:
        logits = self._logits_for_head(embedding, self.symptom_head)
        return self._prediction_from_logits(logits, self.symptom_head["labels"])

    def _logits_for_head(self, embedding: np.ndarray, head: Dict[str, Any]) -> torch.Tensor:
        vector = torch.as_tensor(embedding, dtype=torch.float32, device=self.device).reshape(1, -1)
        if vector.shape[1] != head["weight"].shape[1]:
            raise RuntimeError(
                f"Embedding dimension {vector.shape[1]} does not match head input dimension {head['weight'].shape[1]}."
            )
        logits = vector @ head["weight"].T + head["bias"]
        return logits.squeeze(0)

    def _prediction_from_logits(self, logits: torch.Tensor, labels: list[str]) -> Prediction:
        probabilities = torch.softmax(logits, dim=0)
        index = int(torch.argmax(probabilities).item())
        return Prediction(label=labels[index], confidence=float(probabilities[index].item()))


def build_region_scorer(settings: Dict[str, Any]) -> RegionScorer:
    """Create the configured scoring backend."""

    config = ClassifierConfig(
        backend=str(settings.get("classifier_backend", "heuristic")),
        crop_head_path=settings.get("crop_classifier_head_path"),
        symptom_head_path=settings.get("symptom_classifier_head_path"),
        device=str(settings.get("classifier_device", settings.get("dino_device", "cpu"))),
        crop_hint_logit_bias=float(settings.get("crop_hint_logit_bias", 0.0)),
        allow_mock_fallback=bool(settings.get("allow_mock_fallback", True)),
    )
    try:
        if config.backend.lower() == "torch_heads":
            return TorchHeadRegionScorer(config)
        return HeuristicRegionScorer()
    except Exception:
        if config.allow_mock_fallback:
            return HeuristicRegionScorer()
        raise
