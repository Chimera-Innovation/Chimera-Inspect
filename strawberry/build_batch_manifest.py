#!/usr/bin/env python3
"""Create or extend a manifest for resumable strawberry batch processing."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from batch_utils import MANIFEST_FIELDS, STATUS_PENDING, deterministic_image_id, iter_images, normalize_manifest_row, now_iso, read_manifest_rows, write_manifest_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite-status", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    image_paths = iter_images(args.image_dir, recursive=args.recursive)
    manifest_csv = args.output_dir / "batch_manifest.csv"
    existing_rows = {row["image_id"]: normalize_manifest_row(row) for row in read_manifest_rows(manifest_csv)}

    rows = []
    for index, image_path in enumerate(image_paths):
        image_id = deterministic_image_id(image_path, args.image_dir)
        batch_index = index // max(args.chunk_size, 1) + 1
        batch_id = f"batch_{batch_index:04d}"
        relative_path = image_path.resolve().relative_to(args.image_dir.resolve())
        created_at = now_iso()
        row: Dict[str, str] = {
            "image_id": image_id,
            "image_name": image_path.name,
            "image_path": str(image_path.resolve()),
            "relative_path": str(relative_path).replace("\\", "/"),
            "batch_id": batch_id,
            "status_overall": STATUS_PENDING,
            "error_count": "0",
            "last_error": "",
            "created_at": created_at,
            "updated_at": created_at,
        }
        for stage in ("yolo", "sam", "leaf", "dino", "vllm", "qc"):
            row[f"{stage}_status"] = STATUS_PENDING

        existing = existing_rows.get(image_id)
        if existing:
            row["created_at"] = existing.get("created_at") or created_at
            if not args.overwrite_status:
                for field in MANIFEST_FIELDS:
                    if field.endswith("_status") or field in {"status_overall", "error_count", "last_error", "batch_id"}:
                        row[field] = existing.get(field, row.get(field, ""))
                row["updated_at"] = existing.get("updated_at") or row["updated_at"]
        rows.append(normalize_manifest_row(row))

    write_manifest_rows(manifest_csv, rows)
    print({
        "image_count": len(rows),
        "manifest_csv": str(manifest_csv),
        "manifest_jsonl": str(manifest_csv.with_suffix(".jsonl")),
        "chunk_size": args.chunk_size,
        "batch_count": len({row["batch_id"] for row in rows}),
    })


if __name__ == "__main__":
    main()
