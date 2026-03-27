#!/usr/bin/env python3
"""
Convert SAM-refined YOLO crop outputs into a DINO/ROI training manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--min-mask-area", type=int, default=24)
    parser.add_argument("--allowed-classes", nargs="*", default=None)
    parser.add_argument("--source-tag", default="yolo_sam_refined")
    return parser


def load_rows(path: Path) -> List[Dict[str, object]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected a list in {path}")
        return [dict(row) for row in data]
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def save_rows_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def normalize_class(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").split())


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    allowed = None if args.allowed_classes is None else {normalize_class(name) for name in args.allowed_classes}
    input_rows = load_rows(args.sam_manifest)
    exported: List[Dict[str, object]] = []
    class_counts: Counter[str] = Counter()
    skipped_small = 0
    skipped_class = 0

    for row in input_rows:
        class_name = normalize_class(str(row["class_name"]))
        if allowed is not None and class_name not in allowed:
            skipped_class += 1
            continue
        area = int(float(row["mask_area"]))
        if area < args.min_mask_area:
            skipped_small += 1
            continue

        roi_row = {
            "roi_id": str(row["instance_id"]),
            "image_id": str(row["image_id"]),
            "image_name": Path(str(row["image_path"])).name,
            "mask_name": Path(str(row["mask_path"])).name,
            "class_name": class_name,
            "class_id": int(float(row["class_id"])),
            "component_index": "",
            "area": area,
            "bbox_left": int(float(row["refined_left"])),
            "bbox_top": int(float(row["refined_top"])),
            "bbox_right": int(float(row["refined_right"])),
            "bbox_bottom": int(float(row["refined_bottom"])),
            "bbox_width": int(float(row["refined_right"])) - int(float(row["refined_left"])),
            "bbox_height": int(float(row["refined_bottom"])) - int(float(row["refined_top"])),
            "tight_left": int(float(row["tight_left"])),
            "tight_top": int(float(row["tight_top"])),
            "tight_right": int(float(row["tight_right"])),
            "tight_bottom": int(float(row["tight_bottom"])),
            "context_left": int(float(row["context_left"])),
            "context_top": int(float(row["context_top"])),
            "context_right": int(float(row["context_right"])),
            "context_bottom": int(float(row["context_bottom"])),
            "tight_crop_path": str(row["tight_image_path"]),
            "context_crop_path": str(row["context_image_path"]),
            "tight_mask_path": str(row["mask_path"]),
            "context_mask_path": str(row["mask_path"]),
            "source_image_path": str(row["image_path"]),
            "source_label_path": str(row["label_path"]),
            "sam_score": float(row["sam_score"]),
            "overlay_path": str(row.get("overlay_path", "")),
            "source_tag": args.source_tag,
        }
        exported.append(roi_row)
        class_counts[class_name] += 1

    manifest_csv = args.output_dir / "dinov2_roi_manifest.csv"
    manifest_json = args.output_dir / "dinov2_roi_manifest.json"
    summary_json = args.output_dir / "dinov2_roi_manifest_summary.json"
    save_rows_csv(manifest_csv, exported)
    manifest_json.write_text(json.dumps(exported, indent=2), encoding="utf-8")
    summary = {
        "input_manifest": str(args.sam_manifest),
        "output_dir": str(args.output_dir),
        "source_tag": args.source_tag,
        "roi_count": len(exported),
        "class_counts": dict(sorted(class_counts.items())),
        "skipped_small": skipped_small,
        "skipped_class": skipped_class,
        "min_mask_area": args.min_mask_area,
        "allowed_classes": sorted(allowed) if allowed is not None else [],
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"manifest_csv={manifest_csv}")
    print(f"manifest_json={manifest_json}")
    print(f"summary_json={summary_json}")


if __name__ == "__main__":
    main()
