#!/usr/bin/env python3
"""Stage-by-stage batch orchestrator for the Chimera strawberry pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm

from batch_utils import chunked, normalize_manifest_row, read_manifest_rows, select_manifest_rows, write_json

WRAPPER_MAP = {
    "yolo": "run_batch_yolo.py",
    "sam": "run_batch_sam_refine.py",
    "leaf": "run_batch_leaf_sign.py",
    "dino": "run_batch_dino_refine.py",
    "vllm": "run_batch_vllm_reasoning.py",
    "qc": "run_batch_qc.py",
}


def run_and_tee(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert process.stdout is not None
        while True:
            chunk = process.stdout.read(1024)
            if chunk:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                handle.write(chunk)
                handle.flush()
            elif process.poll() is not None:
                break
        return process.wait()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--stages", nargs="+", choices=list(WRAPPER_MAP.keys()), default=list(WRAPPER_MAP.keys()))
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dataset-yaml", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--sam-model-type", default="vit_t")
    parser.add_argument("--sam-checkpoint-path", default="")
    parser.add_argument("--sam-min-mask-area", type=int, default=24)
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--class-map", type=Path, default=None)
    parser.add_argument("--leaf-class-id", type=int, default=None)
    parser.add_argument("--leaf-mode", choices=["embedding_only", "anomaly_stub", "weak_supervision_stub"], default="anomaly_stub")
    parser.add_argument("--leaf-dinov2-model", default="vit_small_patch14_dinov2")
    parser.add_argument("--leaf-dinov2-pretrained", action="store_true")
    parser.add_argument("--settings-yaml", type=Path, default=None)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--font-scale", type=float, default=0.5)
    return parser


def build_stage_command(args: argparse.Namespace, stage: str, image_ids: list[str]) -> list[str]:
    script = Path(__file__).with_name(WRAPPER_MAP[stage])
    command = [sys.executable, str(script), "--manifest-csv", str(args.manifest_csv), "--output-root", str(args.output_root), "--image-id-filter", ",".join(image_ids)]
    if args.batch_id:
        command.extend(["--batch-id", args.batch_id])
    if args.retry_failed:
        command.append("--retry-failed")
    if args.skip_complete:
        command.append("--skip-complete")

    if stage == "yolo":
        if not args.model:
            raise ValueError("--model is required when running the yolo stage.")
        command.extend(["--model", args.model, "--device", args.device, "--imgsz", str(args.imgsz), "--conf", str(args.conf), "--iou", str(args.iou), "--max-det", str(args.max_det)])
        if args.dataset_yaml:
            command.extend(["--dataset-yaml", str(args.dataset_yaml)])
    elif stage == "sam":
        command.extend(["--device", args.device, "--model-type", args.sam_model_type, "--min-mask-area", str(args.sam_min_mask_area)])
        if args.sam_checkpoint_path:
            command.extend(["--checkpoint-path", args.sam_checkpoint_path])
    elif stage == "leaf":
        if not args.mask_dir:
            raise ValueError("--mask-dir is required when running the leaf stage.")
        command.extend(["--mask-dir", str(args.mask_dir)])
        if args.class_map:
            command.extend(["--class-map", str(args.class_map)])
        if args.leaf_class_id is not None:
            command.extend(["--leaf-class-id", str(args.leaf_class_id)])
    elif stage == "dino":
        command.extend(["--leaf-device", args.device, "--leaf-mode", args.leaf_mode, "--leaf-dinov2-model", args.leaf_dinov2_model])
        if args.leaf_dinov2_pretrained:
            command.append("--leaf-dinov2-pretrained")
    elif stage == "vllm":
        if args.settings_yaml:
            command.extend(["--settings-yaml", str(args.settings_yaml)])
    elif stage == "qc":
        if args.dataset_yaml:
            command.extend(["--yolo-dataset-yaml", str(args.dataset_yaml)])
        command.extend(["--font-scale", str(args.font_scale)])

    if args.save_overlays and stage in {"yolo", "sam", "leaf", "qc"}:
        command.append("--save-overlays")
    return command


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected = select_manifest_rows(rows, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit)
    chunks = chunked(selected, args.chunk_size)
    args.output_root.mkdir(parents=True, exist_ok=True)
    log_root = args.output_root / "reports" / "full_pipeline_logs"
    log_root.mkdir(parents=True, exist_ok=True)

    execution_log = []
    total_image_stage_units = sum(len(chunk) for chunk in chunks) * len(args.stages)
    overall_progress = tqdm(total=total_image_stage_units, desc="Overall", unit="img-stage", dynamic_ncols=True)
    stage_progress = tqdm(args.stages, desc="Stages", unit="stage", dynamic_ncols=True, position=1)
    for stage in stage_progress:
        stage_progress.set_postfix_str(stage)
        chunk_progress = tqdm(list(enumerate(chunks, start=1)), desc=f"{stage} chunks", unit="chunk", dynamic_ncols=True, leave=False, position=2)
        for chunk_index, chunk in chunk_progress:
            image_ids = [row["image_id"] for row in chunk]
            chunk_progress.set_postfix_str(f"chunk={chunk_index} imgs={len(image_ids)}")
            overall_progress.set_postfix_str(f"stage={stage} chunk={chunk_index}/{len(chunks)}")
            command = build_stage_command(args, stage, image_ids)
            log_path = log_root / f"{stage}_chunk_{chunk_index:04d}.log"
            return_code = run_and_tee(command, log_path)
            entry = {"stage": stage, "chunk_index": chunk_index, "image_count": len(image_ids), "return_code": return_code, "log_path": str(log_path)}
            execution_log.append(entry)
            overall_progress.update(len(image_ids))
            print(entry)
            if return_code != 0:
                chunk_progress.close()
                stage_progress.close()
                overall_progress.close()
                raise SystemExit(f"Stage {stage} failed for chunk {chunk_index}; see {log_path}")
        chunk_progress.close()
    stage_progress.close()
    overall_progress.close()

    summary_path = args.output_root / "reports" / "run_full_batch_pipeline_summary.json"
    write_json(summary_path, {"stages": args.stages, "execution_log": execution_log})
    print({"summary_json": str(summary_path)})


if __name__ == "__main__":
    main()
