"""Exact similarity index backends using Faiss or NumPy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - optional dependency path
    faiss = None



def load_manifest(manifest_path: str | Path) -> list[dict]:
    """Load manifest rows from a JSONL file."""

    path = Path(manifest_path)
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
    return records



def load_embeddings_from_manifest(records: list[dict]) -> np.ndarray:
    """Load normalized embeddings referenced by manifest rows."""

    vectors: list[np.ndarray] = []
    for record in records:
        embedding_path = record.get("embedding_path")
        if not embedding_path:
            continue
        path = Path(embedding_path)
        if not path.exists():
            continue
        vector = np.load(path).astype(np.float32).reshape(-1)
        vectors.append(vector)
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    return np.stack(vectors, axis=0).astype(np.float32)


class SimilarityBackend:
    """Common exact-search interface for similarity retrieval."""

    def __init__(self) -> None:
        self.records: list[dict] = []
        self.dimension: int = 0

    @property
    def size(self) -> int:
        return len(self.records)

    def build(self, records: list[dict]) -> None:
        raise NotImplementedError

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        raise NotImplementedError

    def save(self, index_path: str) -> None:
        raise NotImplementedError

    def load(self, index_path: str) -> None:
        raise NotImplementedError


@dataclass
class NumpyExactIndex(SimilarityBackend):
    """Exact inner-product search implemented with NumPy."""

    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))

    def __post_init__(self) -> None:
        super().__init__()

    def build(self, records: list[dict]) -> None:
        valid_records: list[dict] = []
        vectors: list[np.ndarray] = []
        for record in records:
            embedding_path = record.get("embedding_path")
            if not embedding_path:
                continue
            path = Path(embedding_path)
            if not path.exists():
                continue
            vector = np.load(path).astype(np.float32).reshape(-1)
            if vector.size == 0:
                continue
            valid_records.append(record)
            vectors.append(vector)
        self.records = valid_records
        if vectors:
            self.matrix = np.stack(vectors, axis=0).astype(np.float32)
            self.dimension = int(self.matrix.shape[1])
        else:
            self.matrix = np.zeros((0, 0), dtype=np.float32)
            self.dimension = 0

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        if self.matrix.size == 0 or top_k <= 0:
            return []
        scores = self.matrix @ query.astype(np.float32).reshape(-1, 1)
        scores = scores.reshape(-1)
        top_k = min(top_k, scores.shape[0])
        indices = np.argsort(scores)[::-1][:top_k]
        return [(int(index), float(scores[index])) for index in indices]

    def save(self, index_path: str) -> None:
        path = Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.matrix.astype(np.float32))
        metadata_path = path.with_name(path.stem + "_meta.json")
        metadata_path.write_text(
            json.dumps({"dimension": self.dimension, "size": self.size}),
            encoding="utf-8",
        )

    def load(self, index_path: str) -> None:
        path = Path(index_path)
        if not path.exists():
            raise FileNotFoundError(f"NumPy similarity index not found: {path}")
        self.matrix = np.load(path).astype(np.float32)
        self.dimension = int(self.matrix.shape[1]) if self.matrix.ndim == 2 and self.matrix.shape[0] > 0 else 0


@dataclass
class FaissExactIndex(SimilarityBackend):
    """Exact inner-product search using Faiss IndexFlatIP."""

    index: object | None = None

    def __post_init__(self) -> None:
        super().__init__()
        if faiss is None:
            raise RuntimeError("Faiss is not installed.")

    def build(self, records: list[dict]) -> None:
        valid_records: list[dict] = []
        vectors: list[np.ndarray] = []
        for record in records:
            embedding_path = record.get("embedding_path")
            if not embedding_path:
                continue
            path = Path(embedding_path)
            if not path.exists():
                continue
            vector = np.load(path).astype(np.float32).reshape(-1)
            if vector.size == 0:
                continue
            valid_records.append(record)
            vectors.append(vector)
        self.records = valid_records
        if not vectors:
            self.index = None
            self.dimension = 0
            return
        matrix = np.stack(vectors, axis=0).astype(np.float32)
        self.dimension = int(matrix.shape[1])
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(matrix)

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        if self.index is None or top_k <= 0:
            return []
        query_matrix = query.astype(np.float32).reshape(1, -1)
        top_k = min(top_k, self.size)
        scores, indices = self.index.search(query_matrix, top_k)
        return [
            (int(indices[0][offset]), float(scores[0][offset]))
            for offset in range(top_k)
            if int(indices[0][offset]) >= 0
        ]

    def save(self, index_path: str) -> None:
        if self.index is None:
            return
        path = Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    def load(self, index_path: str) -> None:
        path = Path(index_path)
        if not path.exists():
            raise FileNotFoundError(f"Faiss similarity index not found: {path}")
        self.index = faiss.read_index(str(path))
        self.dimension = int(self.index.d)
