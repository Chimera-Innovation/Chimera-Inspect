#!/usr/bin/env python3
"""
Evaluate leaf ROI embeddings with nearest-neighbor retrieval and anomaly ranking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--task-type", default="leaf_stress")
    parser.add_argument("--reference-split", default="train")
    parser.add_argument("--query-split", default="val")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--top-k-anomalies", type=int, default=10)
    parser.add_argument("--query-roi-id", default=None)
    return parser


def pairwise_distance(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return torch.cdist(query, reference, p=2)


def nearest_neighbors(
    query_vectors: torch.Tensor,
    reference_vectors: torch.Tensor,
    reference_records: List[Dict[str, object]],
    k: int,
) -> List[List[Dict[str, object]]]:
    distances = pairwise_distance(query_vectors, reference_vectors)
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
    task_records = [row for row in records if row.get("task_type") == args.task_type]
    if not task_records:
        raise RuntimeError(f"No records found for task_type={args.task_type}")

    reference_records = [row for row in task_records if row.get("split") == args.reference_split]
    query_records = [row for row in task_records if row.get("split") == args.query_split]
    if not reference_records:
        raise RuntimeError(f"No reference records found for split={args.reference_split}")
    if not query_records:
        raise RuntimeError(f"No query records found for split={args.query_split}")

    reference_vectors = torch.tensor([row["leaf_projection"] for row in reference_records], dtype=torch.float32)
    query_vectors = torch.tensor([row["leaf_projection"] for row in query_records], dtype=torch.float32)
    neighbor_lists = nearest_neighbors(query_vectors, reference_vectors, reference_records, args.k)

    anomaly_rows: List[Dict[str, object]] = []
    query_lookup: Dict[str, Dict[str, object]] = {}
    for query_record, neighbors in zip(query_records, neighbor_lists):
        anomaly_score = sum(item["distance"] for item in neighbors) / max(len(neighbors), 1)
        row = {
            "roi_id": query_record["roi_id"],
            "class_label": query_record.get("class_label", ""),
            "anomaly_score": anomaly_score,
            "nearest_neighbors": neighbors,
            "metadata": query_record.get("metadata", {}),
        }
        anomaly_rows.append(row)
        query_lookup[query_record["roi_id"]] = row

    anomaly_rows.sort(key=lambda row: row["anomaly_score"], reverse=True)
    top_anomalies = anomaly_rows[: args.top_k_anomalies]

    query_result: Optional[Dict[str, object]] = None
    if args.query_roi_id:
        query_result = query_lookup.get(args.query_roi_id)

    report = {
        "embeddings_path": str(args.embeddings_path),
        "task_type": args.task_type,
        "reference_split": args.reference_split,
        "query_split": args.query_split,
        "reference_count": len(reference_records),
        "query_count": len(query_records),
        "k": args.k,
        "top_anomalous_leaf_rois": top_anomalies,
        "query_result": query_result,
    }

    report_path = args.output_dir / "leaf_retrieval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "reference_count": len(reference_records),
        "query_count": len(query_records),
        "top_anomaly_count": len(top_anomalies),
        "report_path": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
