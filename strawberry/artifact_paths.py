#!/usr/bin/env python3
"""Predictable artifact layout helpers for per-image batch execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from batch_utils import write_json


@dataclass(frozen=True)
class ImageArtifactPaths:
    output_root: Path
    image_id: str
    image_name: str

    @property
    def artifact_root(self) -> Path:
        return self.output_root / "artifacts" / self.image_id

    @property
    def source_dir(self) -> Path:
        return self.artifact_root / "source"

    @property
    def yolo_dir(self) -> Path:
        return self.artifact_root / "yolo"

    @property
    def sam_dir(self) -> Path:
        return self.artifact_root / "sam"

    @property
    def leaf_dir(self) -> Path:
        return self.artifact_root / "leaf"

    @property
    def dino_dir(self) -> Path:
        return self.artifact_root / "dino"

    @property
    def vllm_dir(self) -> Path:
        return self.artifact_root / "vllm"

    @property
    def qc_dir(self) -> Path:
        return self.artifact_root / "qc"

    def stage_dir(self, stage: str) -> Path:
        return getattr(self, f"{stage}_dir")

    def log_path(self, stage: str) -> Path:
        return self.stage_dir(stage) / f"{stage}.log"

    def summary_path(self, stage: str) -> Path:
        return self.stage_dir(stage) / f"{stage}_summary.json"

    def ensure(self) -> None:
        for path in [self.source_dir, self.yolo_dir, self.sam_dir, self.leaf_dir, self.dino_dir, self.vllm_dir, self.qc_dir]:
            path.mkdir(parents=True, exist_ok=True)

    def source_ref_path(self) -> Path:
        return self.source_dir / "source_ref.json"

    def write_source_reference(self, image_path: Path) -> None:
        payload: Dict[str, str] = {"image_id": self.image_id, "image_name": self.image_name, "image_path": str(image_path)}
        write_json(self.source_ref_path(), payload)
