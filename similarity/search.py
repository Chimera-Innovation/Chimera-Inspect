"""Similarity backend loading and query helpers."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from level_c_app.api.schemas import SimilarRegionMatch
from level_c_app.similarity.embedding_store import normalize_embedding
from level_c_app.similarity.faiss_index import FaissExactIndex, NumpyExactIndex, SimilarityBackend, load_manifest
from level_c_app.storage.paths import ArtifactPaths



def build_or_load_similarity_backend(settings: Dict[str, Any], paths: ArtifactPaths) -> tuple[SimilarityBackend, list[dict]]:
    """Build or load the configured similarity backend and return manifest records."""

    manifest_records = load_manifest(paths.manifest_path)
    backend_name = str(settings.get("similarity_backend", "faiss")).lower()
    rebuild = bool(settings.get("similarity_rebuild_on_each_request", True))
    backend: SimilarityBackend
    if backend_name == "faiss":
        try:
            backend = FaissExactIndex()
            index_path = str(paths.faiss_index_path)
        except Exception:
            backend = NumpyExactIndex()
            index_path = str(paths.numpy_index_path)
    else:
        backend = NumpyExactIndex()
        index_path = str(paths.numpy_index_path)

    if not manifest_records:
        backend.build([])
        return backend, []

    if rebuild:
        backend.build(manifest_records)
        try:
            backend.save(index_path)
        except Exception:
            pass
        return backend, manifest_records

    try:
        backend.records = manifest_records
        backend.load(index_path)
    except Exception:
        backend.build(manifest_records)
        try:
            backend.save(index_path)
        except Exception:
            pass
    return backend, manifest_records



def query_similar_regions(
    query_embedding: np.ndarray,
    manifest_records: list[dict],
    backend: SimilarityBackend,
    top_k: int = 3,
    filters: dict[str, Any] | None = None,
    exclude_region_id: str | None = None,
) -> list[SimilarRegionMatch]:
    """Query top similar regions with optional filtering and self-exclusion."""

    if backend.size == 0 or not manifest_records or top_k <= 0:
        return []

    normalized_query = normalize_embedding(query_embedding)
    candidates = backend.search(normalized_query, top_k=max(top_k * 5, backend.size))
    active_filters = filters or {}
    best_by_region_id: dict[str, SimilarRegionMatch] = {}

    for index, score in candidates:
        if index < 0 or index >= len(backend.records):
            continue
        record = backend.records[index]
        region_id = str(record.get("region_id", ""))
        if not region_id:
            continue
        if exclude_region_id and region_id == exclude_region_id:
            continue
        if active_filters.get("crop_label") and record.get("crop_label") != active_filters["crop_label"]:
            continue
        if active_filters.get("symptom_label") and record.get("symptom_label") != active_filters["symptom_label"]:
            continue
        if active_filters.get("exclude_source") and record.get("source") == active_filters["exclude_source"]:
            continue

        candidate_match = SimilarRegionMatch(
            region_id=region_id,
            score=float(score),
            crop_label=record.get("crop_label"),
            symptom_label=record.get("symptom_label"),
            crop_path=record.get("crop_path"),
            embedding_path=record.get("embedding_path"),
        )
        existing_match = best_by_region_id.get(region_id)
        if existing_match is None or candidate_match.score > existing_match.score:
            best_by_region_id[region_id] = candidate_match

    matches = sorted(best_by_region_id.values(), key=lambda item: item.score, reverse=True)
    return matches[:top_k]
