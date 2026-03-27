#!/usr/bin/env python3
"""
Evaluate leaf-sign embeddings with nearest-neighbor retrieval and anomaly ranking.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import torch


VALID_SUFFIXES = {".csv", ".json", ".jsonl"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference-split", default="train")
    parser.add_argument("--query-split", default="val")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--top-k-anomalies", type=int, default=10)
    parser.add_argument("--query-roi-id", default=None)
    parser.add_argument("--patch-manifest", type=Path, default=None)
    return parser


def load_rows(path: Optional[Path]) -> List[Dict[str, object]]:
    if path is None:
        return []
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


def patch_map(rows: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("parent_roi_id") or "")].append(row)
    return grouped


def nearest_neighbors(query_vectors: torch.Tensor, reference_vectors: torch.Tensor, reference_records: List[Dict[str, object]], k: int) -> List[List[Dict[str, object]]]:
    distances = torch.cdist(query_vectors, reference_vectors, p=2)
    top_k = min(k, reference_vectors.shape[0])
    values, indices = torch.topk(distances, k=top_k, dim=1, largest=False)
    results: List[List[Dict[str, object]]] = []
    for row_idx in range(values.shape[0]):
        items: List[Dict[str, object]] = []
        for rank_idx in range(top_k):
            ref_idx = int(indices[row_idx, rank_idx].item())
            items.append({
                "distance": float(values[row_idx, rank_idx].item()),
                "roi_id": reference_records[ref_idx]["roi_id"],
                "class_label": reference_records[ref_idx].get("class_label", ""),
                "metadata": reference_records[ref_idx].get("metadata", {}),
            })
        results.append(items)
    return results


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    payload = torch.load(args.embeddings_path, map_location="cpu")
    records = list(payload.get("records", []))
    if not records:
        raise RuntimeError("No embedding records found")

    reference_records = [row for row in records if row.get("split") == args.reference_split]
    query_records = [row for row in records if row.get("split") == args.query_split]
    if not reference_records:
        reference_records = records
    if not query_records:
        query_records = records

    reference_vectors = torch.tensor([row["embedding"] for row in reference_records], dtype=torch.float32)
    query_vectors = torch.tensor([row["embedding"] for row in query_records], dtype=torch.float32)
    neighbors = nearest_neighbors(query_vectors, reference_vectors, reference_records, args.k)

    centroid = reference_vectors.mean(dim=0, keepdim=True)
    centroid_dist = torch.cdist(query_vectors, centroid, p=2).squeeze(1)
    patch_lookup = patch_map(load_rows(args.patch_manifest))

    anomaly_rows: List[Dict[str, object]] = []
    query_lookup: Dict[str, Dict[str, object]] = {}
    for query_record, neighbor_rows, centroid_distance in zip(query_records, neighbors, centroid_dist):
        knn_distance = sum(item["distance"] for item in neighbor_rows) / max(len(neighbor_rows), 1)
        anomaly_score = float((knn_distance + float(centroid_distance.item())) * 0.5)
        row = {
            "roi_id": query_record["roi_id"],
            "class_label": query_record.get("class_label", ""),
            "split": query_record.get("split", ""),
            "anomaly_score": anomaly_score,
            "centroid_distance": float(centroid_distance.item()),
            "knn_distance": float(knn_distance),
            "nearest_neighbors": neighbor_rows,
            "patch_candidates": patch_lookup.get(query_record["roi_id"], []),
            "metadata": query_record.get("metadata", {}),
        }
        anomaly_rows.append(row)
        query_lookup[row["roi_id"]] = row

    anomaly_rows.sort(key=lambda row: row["anomaly_score"], reverse=True)
    top_anomalies = anomaly_rows[: args.top_k_anomalies]
    selected_query = query_lookup.get(args.query_roi_id) if args.query_roi_id else (top_anomalies[0] if top_anomalies else None)

    report = {
        "embeddings_path": str(args.embeddings_path),
        "feature_mode": payload.get("feature_mode", ""),
        "reference_split": args.reference_split,
        "query_split": args.query_split,
        "reference_count": len(reference_records),
        "query_count": len(query_records),
        "k": args.k,
        "top_anomalous_leaf_rois": top_anomalies,
        "query_result": selected_query,
    }

    report_path = args.output_dir / "leaf_sign_retrieval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "reference_count": len(reference_records),
        "query_count": len(query_records),
        "top_anomaly_count": len(top_anomalies),
        "report_path": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
