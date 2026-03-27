"""Embedding persistence helpers for similarity search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from level_c_app.storage.paths import ArtifactPaths



def normalize_embedding(vec: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalized embedding vector."""

    array = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm == 0.0:
        return array.astype(np.float32)
    return (array / norm).astype(np.float32)



def save_embedding(region_id: str, embedding: np.ndarray, paths: ArtifactPaths, metadata: dict[str, Any]) -> str:
    """Save one normalized region embedding to disk as a .npy artifact."""

    del metadata  # reserved for future filename/versioning extensions
    normalized = normalize_embedding(embedding)
    target = paths.embeddings_dir / f"{region_id}.npy"
    np.save(target, normalized.astype(np.float32))
    return str(target)



def append_manifest_row(manifest_path: str, row: dict[str, Any]) -> None:
    """Append one JSONL row to the embedding manifest."""

    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file_obj:
        file_obj.write(json.dumps(row, ensure_ascii=True) + "\n")
