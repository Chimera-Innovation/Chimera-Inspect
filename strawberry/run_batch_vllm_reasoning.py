#!/usr/bin/env python3
"""Batch wrapper for per-image multimodal reasoning over batch artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import yaml
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from artifact_paths import ImageArtifactPaths
from batch_utils import STATUS_COMPLETE, STATUS_FAILED, STATUS_SKIPPED, normalize_manifest_row, read_json, read_manifest_rows, select_manifest_rows, set_stage_status, stage_dependency_ready, summarize_stage_status, write_json, write_manifest_rows
from reason.llava_client import build_llava_client


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--settings-yaml", type=Path, default=Path("/mnt/d/Chimera-Inspect/config/settings.yaml"))
    parser.add_argument("--use-source-image", action="store_true")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    return parser


def load_settings(path: Path) -> Dict[str, object]:
    if path.exists():
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {}


def choose_reason_image(paths: ImageArtifactPaths, source_image: str, use_source_image: bool) -> str:
    if use_source_image:
        return source_image
    qc_image = paths.qc_dir / "panel" / f"{paths.image_id}_qc.png"
    if qc_image.exists():
        return str(qc_image)
    return source_image


def build_prompt(row: Dict[str, str], paths: ImageArtifactPaths) -> str:
    yolo_summary = read_json(paths.summary_path("yolo"), default={}) or {}
    sam_summary = read_json(paths.summary_path("sam"), default={}) or {}
    leaf_summary = read_json(paths.summary_path("leaf"), default={}) or {}
    leaf_anomaly = read_json(paths.dino_dir / "leaf_sign" / "leaf_sign_anomaly_scores.json", default={}) or {}
    top_leaf_score = None
    if isinstance(leaf_anomaly, dict):
        top_leaf_score = leaf_anomaly.get("top_anomaly_score")
    if top_leaf_score is None and isinstance(leaf_anomaly, list) and leaf_anomaly:
        top_leaf_score = leaf_anomaly[0].get("anomaly_score")
    fruit_classes = sorted((yolo_summary.get("class_id_counts") or {}).keys())
    return (
        'You are reviewing one strawberry field image. Return only valid JSON with keys '
        '"visual_summary", "possible_stressors", "evidence_tags", and "confidence_notes".\n'
        f'- image_id: {row["image_id"]}\n'
        f'- fruit_classes_detected: {fruit_classes}\n'
        f'- sam_refined_instances: {sam_summary.get("refined_instances", 0)}\n'
        f'- leaf_roi_count: {leaf_summary.get("leaf_roi_count", 0)}\n'
        f'- top_leaf_anomaly_score: {top_leaf_score}\n'
        'Rules:\n- Describe visible evidence only.\n- Suggest possible stressors, not a definitive diagnosis.\n- Mention uncertainty when appropriate.\n'
    )


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected = select_manifest_rows(rows, stage="vllm", batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit, retry_failed=args.retry_failed, skip_complete=args.skip_complete)
    settings = load_settings(args.settings_yaml)
    client = build_llava_client(settings)

    attempted = 0
    progress = tqdm(selected, desc="Reasoning", unit="img", dynamic_ncols=True)
    for row in progress:
        attempted += 1
        progress.set_postfix_str(row["image_id"][:24])
        paths = ImageArtifactPaths(args.output_root, row["image_id"], row["image_name"])
        paths.ensure()
        if not stage_dependency_ready(row, "vllm"):
            set_stage_status(row, "vllm", STATUS_SKIPPED, last_error="no_upstream_artifacts")
            continue

        image_path = choose_reason_image(paths, row["image_path"], args.use_source_image)
        prompt = build_prompt(row, paths)
        result = client.analyze_region(image_path=image_path, prompt=prompt)
        payload = {"image_id": row["image_id"], "image_path": image_path, "called": bool(result.called), "visual_summary": result.visual_summary, "issue_categories": list(result.issue_categories), "raw_json": result.raw_json, "prompt": prompt}
        write_json(paths.vllm_dir / "reasoning.json", payload)
        if result.called:
            write_json(paths.summary_path("vllm"), payload)
            set_stage_status(row, "vllm", STATUS_COMPLETE)
        else:
            set_stage_status(row, "vllm", STATUS_FAILED, last_error=json.dumps(result.raw_json)[:500], increment_error=True)

    progress.close()
    write_manifest_rows(args.manifest_csv, rows)
    report = {"stage": "vllm", "attempted": attempted, "selected": len(selected), "status_counts": summarize_stage_status(rows, "vllm")}
    write_json(args.output_root / "reports" / "run_batch_vllm_reasoning_summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
