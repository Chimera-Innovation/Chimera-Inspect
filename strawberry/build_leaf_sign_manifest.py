#!/usr/bin/env python3
"""
Build a dedicated manifest for the leaf-sign branch.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional


VALID_SUFFIXES = {".csv", ".json", ".jsonl"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaf-roi-manifest", required=True, type=Path)
    parser.add_argument("--leaf-features", type=Path, default=None)
    parser.add_argument("--patch-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--strict-files", action="store_true")
    parser.add_argument("--print-samples", type=int, default=3)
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


def save_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def file_ok(path_text: object) -> bool:
    text = str(path_text or "").strip()
    return bool(text) and Path(text).exists()


def build_feature_map(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    return {str(row.get("roi_id") or ""): row for row in rows}


def build_patch_map(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("parent_roi_id") or "")].append(row)
    output: Dict[str, Dict[str, object]] = {}
    for roi_id, patch_rows in grouped.items():
        patch_row_path = str(patch_rows[0].get("patch_row_path") or "") if patch_rows else ""
        output[roi_id] = {
            "patch_count": len(patch_rows),
            "patch_manifest_path": patch_row_path,
        }
    return output


def assign_splits(rows: List[Dict[str, object]], val_fraction: float, seed: int) -> None:
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        group_id = str(row.get("image_id") or row.get("source_image") or row["roi_id"])
        groups[group_id].append(row)
    group_ids = sorted(groups)
    if len(group_ids) <= 1:
        for row in rows:
            row["split"] = "train"
        return
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    val_count = max(1, int(round(len(group_ids) * val_fraction)))
    if val_count >= len(group_ids):
        val_count = len(group_ids) - 1
    val_ids = set(group_ids[:val_count])
    for group_id, group_rows in groups.items():
        split = "val" if group_id in val_ids else "train"
        for row in group_rows:
            row["split"] = split


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    roi_rows = load_rows(args.leaf_roi_manifest)
    feature_rows = load_rows(args.leaf_features)
    patch_rows = load_rows(args.patch_manifest)
    if args.limit is not None:
        roi_rows = roi_rows[: args.limit]

    feature_map = build_feature_map(feature_rows)
    patch_map = build_patch_map(patch_rows)

    manifest_rows: List[Dict[str, object]] = []
    missing_required = 0
    feature_coverage = 0
    patch_coverage = 0

    for row in roi_rows:
        roi_id = str(row.get("roi_id") or "")
        feature_row = feature_map.get(roi_id, {})
        patch_info = patch_map.get(roi_id, {})
        mask_path = str(row.get("mask_path") or row.get("tight_mask_path") or row.get("context_mask_path") or "")
        manifest_row = {
            "roi_id": roi_id,
            "task_type": "leaf_sign",
            "source_branch": "leaf_segmentation",
            "tight_crop_path": str(row.get("tight_crop_path") or ""),
            "context_crop_path": str(row.get("context_crop_path") or row.get("context_path") or ""),
            "mask_path": mask_path,
            "feature_row_path": str(feature_row.get("feature_json_path") or ""),
            "patch_manifest_path": str(patch_info.get("patch_manifest_path") or ""),
            "class_label": str(row.get("class_name") or ""),
            "split": "",
            "metadata_json": json.dumps({
                "source_roi_row": row,
                "feature_summary": {
                    "patchiness_score": feature_row.get("patchiness_score"),
                    "edge_discoloration_proxy": feature_row.get("edge_discoloration_proxy"),
                    "spot_density_proxy": feature_row.get("spot_density_proxy"),
                },
                "patch_count": patch_info.get("patch_count", 0),
            }, ensure_ascii=True),
            "source_image": str(row.get("source_image") or row.get("source_image_path") or ""),
            "image_id": str(row.get("image_id") or ""),
            "bbox_xyxy": str(row.get("bbox_xyxy") or ""),
            "pixel_area": int(float(row.get("pixel_area") or 0)),
            "patch_count": int(patch_info.get("patch_count", 0) or 0),
        }
        missing_fields = [
            field for field in ("tight_crop_path", "context_crop_path", "mask_path")
            if not file_ok(manifest_row.get(field))
        ]
        if missing_fields:
            missing_required += 1
            if args.strict_files:
                raise FileNotFoundError(f"Missing required files for {roi_id}: {missing_fields}")
            continue
        if manifest_row["feature_row_path"] and file_ok(manifest_row["feature_row_path"]):
            feature_coverage += 1
        if manifest_row["patch_manifest_path"] and file_ok(manifest_row["patch_manifest_path"]):
            patch_coverage += 1
        manifest_rows.append(manifest_row)

    assign_splits(manifest_rows, args.val_fraction, args.seed)

    manifest_csv = args.output_dir / "leaf_sign_manifest.csv"
    manifest_jsonl = args.output_dir / "leaf_sign_manifest.jsonl"
    report_json = args.output_dir / "leaf_sign_manifest_report.json"
    save_csv(manifest_csv, manifest_rows)
    save_jsonl(manifest_jsonl, manifest_rows)

    split_counts = Counter(row["split"] for row in manifest_rows)
    report = {
        "leaf_roi_input_rows": len(roi_rows),
        "manifest_rows": len(manifest_rows),
        "split_counts": dict(sorted(split_counts.items())),
        "feature_coverage": feature_coverage,
        "patch_coverage": patch_coverage,
        "missing_required_rows": missing_required,
        "leaf_features_path": str(args.leaf_features) if args.leaf_features else "",
        "patch_manifest_path": str(args.patch_manifest) if args.patch_manifest else "",
        "manifest_csv": str(manifest_csv),
        "manifest_jsonl": str(manifest_jsonl),
        "seed": args.seed,
        "val_fraction": args.val_fraction,
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    for row in manifest_rows[: max(0, args.print_samples)]:
        print(json.dumps(row, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_jsonl={manifest_jsonl}")
    print(f"report_json={report_json}")


if __name__ == "__main__":
    main()
