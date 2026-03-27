"""Centralized artifact path helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ArtifactPaths:
    """Resolved locations for all app output directories."""

    root: Path
    data_root: Path
    input_dir: Path
    selected_dir: Path
    masks_dir: Path
    crops_dir: Path
    overlays_dir: Path
    results_dir: Path
    rejected_dir: Path
    logs_dir: Path
    embeddings_dir: Path
    similarity_index_dir: Path
    manifest_path: Path
    faiss_index_path: Path
    numpy_index_path: Path
    numpy_index_metadata_path: Path



def get_artifact_paths(root_dir: str | Path = ".") -> ArtifactPaths:
    """Create and return standard artifact directories."""

    root = Path(root_dir).resolve()
    data_root = root / "data"
    similarity_index_dir = data_root / "similarity_index"
    paths = ArtifactPaths(
        root=root,
        data_root=data_root,
        input_dir=data_root / "input",
        selected_dir=data_root / "selected",
        masks_dir=data_root / "masks",
        crops_dir=data_root / "crops",
        overlays_dir=data_root / "overlays",
        results_dir=data_root / "results",
        rejected_dir=data_root / "rejected",
        logs_dir=data_root / "logs",
        embeddings_dir=data_root / "embeddings",
        similarity_index_dir=similarity_index_dir,
        manifest_path=similarity_index_dir / "embedding_manifest.jsonl",
        faiss_index_path=similarity_index_dir / "similarity_index.faiss",
        numpy_index_path=similarity_index_dir / "similarity_index.npy",
        numpy_index_metadata_path=similarity_index_dir / "similarity_index_meta.json",
    )
    for path in (
        paths.input_dir,
        paths.selected_dir,
        paths.masks_dir,
        paths.crops_dir,
        paths.overlays_dir,
        paths.results_dir,
        paths.rejected_dir,
        paths.logs_dir,
        paths.embeddings_dir,
        paths.similarity_index_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    return paths
