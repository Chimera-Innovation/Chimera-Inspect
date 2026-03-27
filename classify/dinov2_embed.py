"""DINOv2 embedding interface using the local Facebook Research repo plus fallback."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Protocol

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency path
    torch = None


class DINOEmbedder(Protocol):
    """Interface for computing DINO-style embeddings."""

    def embed(self, image: np.ndarray) -> np.ndarray:
        """Return a fixed-size embedding vector."""


@dataclass
class DINOv2Config:
    """Configuration for loading a DINOv2 backbone from a local repo."""

    backend: str = "dinov2"
    repo_path: str = "/mnt/d/dinov2"
    model_name: str = "dinov2_vitb14"
    device: str = "cpu"
    input_size: int = 518
    allow_mock_fallback: bool = True


class MockDINOEmbedder:
    """Deterministic lightweight embedding for local development."""

    def embed(self, image: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA)
        channels = resized.astype(np.float32).reshape(-1, 3)
        mean = channels.mean(axis=0)
        std = channels.std(axis=0)
        hist_b = cv2.calcHist([resized], [0], None, [8], [0, 256]).flatten()
        hist_g = cv2.calcHist([resized], [1], None, [8], [0, 256]).flatten()
        hist_r = cv2.calcHist([resized], [2], None, [8], [0, 256]).flatten()
        vector = np.concatenate([mean, std, hist_b, hist_g, hist_r]).astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm


class LocalDINOv2Embedder:
    """Real DINOv2 embedder loaded from the local Facebook Research repo."""

    def __init__(self, config: DINOv2Config) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for the real DINOv2 backend.")
        self.config = config
        self.repo_path = Path(config.repo_path).resolve()
        if not self.repo_path.exists():
            raise FileNotFoundError(f"DINOv2 repo not found: {self.repo_path}")
        self.device = torch.device(config.device)
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

    def _load_model(self) -> torch.nn.Module:
        repo_path_str = str(self.repo_path)
        if repo_path_str not in sys.path:
            sys.path.insert(0, repo_path_str)
        return torch.hub.load(repo_or_dir=repo_path_str, model=self.config.model_name, source="local")

    def embed(self, image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self._preprocess(rgb)
        inference_context = torch.inference_mode()
        autocast_context = self._autocast_context()
        with inference_context, autocast_context:
            output = self.model.forward_features(tensor)
        embedding = self._extract_embedding(output)
        vector = embedding.detach().cpu().numpy().astype(np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def _preprocess(self, image_rgb: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(
            image_rgb,
            (self.config.input_size, self.config.input_size),
            interpolation=cv2.INTER_AREA,
        )
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor.unsqueeze(0).to(self.device)

    def _extract_embedding(self, output: Any) -> torch.Tensor:
        if isinstance(output, dict):
            for key in ("x_norm_clstoken", "x_prenorm", "x_norm_patchtokens"):
                value = output.get(key)
                if value is None:
                    continue
                if key == "x_norm_patchtokens":
                    return value.mean(dim=1)
                return value
        if isinstance(output, torch.Tensor):
            return output
        raise RuntimeError("Unsupported DINOv2 output structure.")

    def _autocast_context(self) -> Any:
        if self.device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def build_dino_embedder(settings: Dict[str, Any]) -> DINOEmbedder:
    """Create the configured DINOv2 backend."""

    config = DINOv2Config(
        backend=str(settings.get("dino_backend", "dinov2")),
        repo_path=str(settings.get("dinov2_repo_path", "/mnt/d/dinov2")),
        model_name=str(settings.get("dinov2_model_name", "dinov2_vitb14")),
        device=str(settings.get("dino_device", "cpu")),
        input_size=int(settings.get("dinov2_input_size", 518)),
        allow_mock_fallback=bool(settings.get("allow_mock_fallback", True)),
    )
    try:
        if config.backend.lower() == "dinov2":
            return LocalDINOv2Embedder(config)
        return MockDINOEmbedder()
    except Exception:
        if config.allow_mock_fallback:
            return MockDINOEmbedder()
        raise
