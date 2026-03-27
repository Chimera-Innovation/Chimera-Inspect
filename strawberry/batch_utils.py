#!/usr/bin/env python3
"""Shared helpers for manifest-driven batch orchestration."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
STAGES = ["yolo", "sam", "leaf", "dino", "vllm", "qc"]
STATUS_PENDING = "pending"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"
STATUS_IN_PROGRESS = "in_progress"
STATUS_VALUES = {STATUS_PENDING, STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, STATUS_IN_PROGRESS}

MANIFEST_FIELDS = [
    "image_id",
    "image_name",
    "image_path",
    "relative_path",
    "batch_id",
    "status_overall",
    "yolo_status",
    "sam_status",
    "leaf_status",
    "dino_status",
    "vllm_status",
    "qc_status",
    "error_count",
    "last_error",
    "created_at",
    "updated_at",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def slugify(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return text or "image"


def deterministic_image_id(image_path: Path, image_root: Path) -> str:
    rel = image_path.resolve().relative_to(image_root.resolve())
    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:10]
    return f"{slugify(image_path.stem)}_{digest}"


def iter_images(image_dir: Path, recursive: bool = False) -> List[Path]:
    iterator = image_dir.rglob("*") if recursive else image_dir.glob("*")
    return sorted(path for path in iterator if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def read_manifest_rows(manifest_csv: Path) -> List[Dict[str, str]]:
    if not manifest_csv.exists():
        return []
    with manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_manifest_rows(manifest_csv: Path, rows: Sequence[Dict[str, object]]) -> None:
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    with manifest_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            payload = {field: row.get(field, "") for field in MANIFEST_FIELDS}
            writer.writerow(payload)
    jsonl_path = manifest_csv.with_suffix(".jsonl")
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = {field: row.get(field, "") for field in MANIFEST_FIELDS}
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def compute_overall_status(row: Dict[str, object]) -> str:
    statuses = [str(row.get(f"{stage}_status", STATUS_PENDING) or STATUS_PENDING) for stage in STAGES]
    if any(status == STATUS_FAILED for status in statuses):
        return STATUS_FAILED
    if all(status in {STATUS_COMPLETE, STATUS_SKIPPED} for status in statuses):
        return STATUS_COMPLETE
    if any(status in {STATUS_COMPLETE, STATUS_SKIPPED, STATUS_IN_PROGRESS} for status in statuses):
        return STATUS_IN_PROGRESS
    return STATUS_PENDING


def normalize_manifest_row(row: Dict[str, object]) -> Dict[str, str]:
    normalized = {field: str(row.get(field, "") or "") for field in MANIFEST_FIELDS}
    for stage in STAGES:
        key = f"{stage}_status"
        if normalized[key] not in STATUS_VALUES:
            normalized[key] = STATUS_PENDING
    normalized["error_count"] = str(int(normalized.get("error_count") or "0"))
    if not normalized["created_at"]:
        normalized["created_at"] = now_iso()
    if not normalized["updated_at"]:
        normalized["updated_at"] = normalized["created_at"]
    normalized["status_overall"] = compute_overall_status(normalized)
    return normalized


def set_stage_status(row: Dict[str, str], stage: str, status: str, last_error: str = "", increment_error: bool = False) -> None:
    row[f"{stage}_status"] = status
    if increment_error:
        row["error_count"] = str(int(row.get("error_count") or "0") + 1)
    if last_error:
        row["last_error"] = last_error[:500]
    elif status != STATUS_FAILED:
        row["last_error"] = ""
    row["updated_at"] = now_iso()
    row["status_overall"] = compute_overall_status(row)


def parse_image_id_filter(value: Optional[str]) -> Optional[set[str]]:
    if not value:
        return None
    items = {item.strip() for item in value.split(",") if item.strip()}
    return items or None


def select_manifest_rows(rows: Sequence[Dict[str, str]], *, stage: Optional[str] = None, batch_id: Optional[str] = None, image_id_filter: Optional[str] = None, limit: Optional[int] = None, retry_failed: bool = False, skip_complete: bool = False) -> List[Dict[str, str]]:
    selected: List[Dict[str, str]] = []
    allowed_ids = parse_image_id_filter(image_id_filter)
    for row in rows:
        if batch_id and row.get("batch_id") != batch_id:
            continue
        if allowed_ids and row.get("image_id") not in allowed_ids:
            continue
        if stage:
            stage_status = row.get(f"{stage}_status", STATUS_PENDING)
            if retry_failed and stage_status != STATUS_FAILED:
                continue
            if skip_complete and stage_status == STATUS_COMPLETE:
                continue
        selected.append(row)
        if limit is not None and len(selected) >= limit:
            break
    return selected


def chunked(items: Sequence[Dict[str, str]], chunk_size: int) -> List[List[Dict[str, str]]]:
    if chunk_size <= 0:
        return [list(items)]
    return [list(items[index:index + chunk_size]) for index in range(0, len(items), chunk_size)]


def stage_dependency_ready(row: Dict[str, str], stage: str) -> bool:
    if stage == "yolo":
        return True
    if stage == "sam":
        return row.get("yolo_status") == STATUS_COMPLETE
    if stage == "leaf":
        return True
    if stage == "dino":
        return row.get("sam_status") == STATUS_COMPLETE or row.get("leaf_status") == STATUS_COMPLETE
    if stage == "vllm":
        return any(row.get(f"{name}_status") == STATUS_COMPLETE for name in ("yolo", "sam", "leaf", "dino"))
    if stage == "qc":
        return True
    return True


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json(path: Path, default: object = None) -> object:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def find_file_by_stem(directory: Path, stem: str) -> Optional[Path]:
    if not directory.exists():
        return None
    matches = sorted(path for path in directory.rglob("*") if path.is_file() and path.stem == stem)
    return matches[0] if matches else None


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dest: Path) -> None:
    ensure_parent(dest)
    if dest.exists():
        return
    try:
        os.link(src, dest)
    except Exception:
        shutil.copy2(src, dest)


def run_logged_command(command: Sequence[str], log_path: Path, cwd: Optional[Path] = None) -> subprocess.CompletedProcess[str]:
    ensure_parent(log_path)
    result = subprocess.run(list(command), cwd=str(cwd) if cwd else None, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    log_path.write_text(result.stdout or "", encoding="utf-8")
    return result


def parse_label_counts(label_path: Path) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    if not label_path.exists():
        return {}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            counts[parts[0]] += 1
    return dict(counts)


def summarize_stage_status(rows: Sequence[Dict[str, str]], stage: str) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[row.get(f"{stage}_status", STATUS_PENDING)] += 1
    return dict(counts)


def summarize_all_status(rows: Sequence[Dict[str, str]]) -> Dict[str, object]:
    overall = Counter(row.get("status_overall", STATUS_PENDING) for row in rows)
    by_stage = {stage: summarize_stage_status(rows, stage) for stage in STAGES}
    return {"image_count": len(rows), "overall": dict(overall), "by_stage": by_stage}
