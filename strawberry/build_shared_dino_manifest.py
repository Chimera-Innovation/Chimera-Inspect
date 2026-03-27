#!/usr/bin/env python3
"""
Build a shared DINO manifest spanning fruit/flower refinement and leaf-stress tasks.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

REQUIRED_FILE_FIELDS = ["image_path", "tight_crop_path", "context_crop_path"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fruit-manifest", action="append", default=[], type=Path)
    parser.add_argument("--leaf-manifest", action="append", default=[], type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--strict-files", action="store_true")
    parser.add_argument("--max-fruit-rows", type=int, default=None)
    parser.add_argument("--max-leaf-rows", type=int, default=None)
    parser.add_argument("--print-samples", type=int, default=3)
    parser.add_argument("--leaf-label-mode", choices=["none", "leaf"], default="none")
    return parser


def load_rows(path: Path) -> List[Dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected list in {path}")
        return [dict(row) for row in data]
    if suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def json_string(value: object) -> str:
    return json.dumps(value, ensure_ascii=True)


def to_int(value: object, default: int = 0) -> int:
    if value in (None, ""):
        return default
    return int(float(value))


def normalize_optional(value: object) -> str:
    text = str(value).strip()
    return text if text else ""


def file_ok(path_value: str) -> bool:
    return bool(path_value) and Path(path_value).exists()


def fruit_row_to_shared(row: Dict[str, object]) -> Dict[str, object]:
    bbox = {
        "left": to_int(row.get("bbox_left")),
        "top": to_int(row.get("bbox_top")),
        "right": to_int(row.get("bbox_right")),
        "bottom": to_int(row.get("bbox_bottom")),
    }
    return {
        "roi_id": str(row["roi_id"]),
        "task_type": "fruit_flower_refinement",
        "source_branch": "yolo_sam",
        "image_path": str(row.get("source_image_path") or row.get("image_path") or row.get("tight_crop_path")),
        "tight_crop_path": str(row.get("tight_crop_path", "")),
        "context_crop_path": str(row.get("context_crop_path", "")),
        "mask_path": str(row.get("tight_mask_path") or row.get("mask_path") or row.get("context_mask_path") or ""),
        "class_label": str(row.get("class_name") or row.get("class_label") or ""),
        "bbox": json_string(bbox),
        "area": to_int(row.get("area")),
        "split": normalize_optional(row.get("split", "")),
        "morphology_features": "",
        "metadata_json": json_string(row),
        "image_id": str(row.get("image_id", "")),
    }


def leaf_row_to_shared(row: Dict[str, object], leaf_label_mode: str) -> Dict[str, object]:
    bbox = {
        "left": to_int(row.get("bbox_left")),
        "top": to_int(row.get("bbox_top")),
        "right": to_int(row.get("bbox_right")),
        "bottom": to_int(row.get("bbox_bottom")),
    }
    morphology = {
        "area": row.get("area"),
        "perimeter": row.get("perimeter"),
        "aspect_ratio": row.get("aspect_ratio"),
        "solidity": row.get("solidity"),
        "extent": row.get("extent"),
        "convex_hull_ratio": row.get("convex_hull_ratio") or row.get("convex_hull_area_ratio"),
        "eccentricity": row.get("eccentricity"),
        "contour_roughness_proxy": row.get("contour_roughness_proxy") or row.get("contour_roughness"),
        "circularity": row.get("circularity"),
    }
    return {
        "roi_id": str(row["roi_id"]),
        "task_type": "leaf_stress",
        "source_branch": "leaf_segmentation",
        "image_path": str(row.get("source_image_path") or row.get("image_path") or row.get("tight_crop_path")),
        "tight_crop_path": str(row.get("tight_crop_path", "")),
        "context_crop_path": str(row.get("context_crop_path", "")),
        "mask_path": str(row.get("tight_mask_path") or row.get("mask_path") or row.get("context_mask_path") or ""),
        "class_label": "leaf" if leaf_label_mode == "leaf" else "",
        "bbox": json_string(bbox),
        "area": to_int(row.get("area")),
        "split": normalize_optional(row.get("split", "")),
        "morphology_features": json_string(morphology),
        "metadata_json": json_string(row),
        "image_id": str(row.get("image_id", "")),
    }


def assign_splits(rows: List[Dict[str, object]], val_fraction: float, seed: int) -> None:
    pending: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        if normalize_optional(row.get("split", "")):
            continue
        label_key = normalize_optional(row.get("class_label", "")) or "_unlabeled"
        pending[(str(row["task_type"]), label_key)].append(row)
    rng = random.Random(seed)
    for grouped_rows in pending.values():
        rng.shuffle(grouped_rows)
        if len(grouped_rows) == 1:
            grouped_rows[0]["split"] = "train"
            continue
        val_count = max(1, int(round(len(grouped_rows) * val_fraction)))
        if val_count >= len(grouped_rows):
            val_count = len(grouped_rows) - 1
        for row in grouped_rows[:val_count]:
            row["split"] = "val"
        for row in grouped_rows[val_count:]:
            row["split"] = "train"


def save_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def maybe_limit(rows: List[Dict[str, object]], max_rows: int | None) -> List[Dict[str, object]]:
    return rows if max_rows is None or len(rows) <= max_rows else rows[:max_rows]


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fruit_rows: List[Dict[str, object]] = []
    leaf_rows: List[Dict[str, object]] = []
    for path in args.fruit_manifest:
        fruit_rows.extend(load_rows(path))
    for path in args.leaf_manifest:
        leaf_rows.extend(load_rows(path))

    fruit_rows = maybe_limit(fruit_rows, args.max_fruit_rows)
    leaf_rows = maybe_limit(leaf_rows, args.max_leaf_rows)

    shared_rows = [fruit_row_to_shared(row) for row in fruit_rows]
    shared_rows.extend(leaf_row_to_shared(row, args.leaf_label_mode) for row in leaf_rows)
    assign_splits(shared_rows, args.val_fraction, args.seed)

    kept: List[Dict[str, object]] = []
    missing_file_count = 0
    for row in shared_rows:
        missing = [field for field in REQUIRED_FILE_FIELDS if not file_ok(str(row.get(field, "")))]
        if missing:
            missing_file_count += 1
            if args.strict_files:
                raise FileNotFoundError(f"Missing required files for {row['roi_id']}: {missing}")
            continue
        kept.append(row)

    manifest_csv = args.output_dir / "shared_dino_manifest.csv"
    manifest_jsonl = args.output_dir / "shared_dino_manifest.jsonl"
    report_json = args.output_dir / "shared_dino_manifest_report.json"
    save_csv(manifest_csv, kept)
    save_jsonl(manifest_jsonl, kept)

    task_counts = Counter(row["task_type"] for row in kept)
    class_counts = Counter((row["task_type"], normalize_optional(row.get("class_label", "")) or "_unlabeled") for row in kept)
    split_counts = Counter(row["split"] for row in kept)
    report = {
        "total_rows": len(kept),
        "rows_by_task_type": dict(sorted(task_counts.items())),
        "rows_by_class_label": {f"{task}:{label}": count for (task, label), count in sorted(class_counts.items())},
        "missing_file_count": missing_file_count,
        "split_counts": dict(sorted(split_counts.items())),
        "fruit_input_rows": len(fruit_rows),
        "leaf_input_rows": len(leaf_rows),
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "manifest_csv": str(manifest_csv),
        "manifest_jsonl": str(manifest_jsonl),
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    for row in kept[: max(0, args.print_samples)]:
        print(json.dumps(row, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_jsonl={manifest_jsonl}")
    print(f"report_json={report_json}")


if __name__ == "__main__":
    main()
