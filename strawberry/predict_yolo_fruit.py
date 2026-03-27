#!/usr/bin/env python3
"""
Run YOLO fruit and flower detection inference and export YOLO-format labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to trained YOLO checkpoint")
    parser.add_argument("--dataset-yaml", type=Path, default=None, help="Optional dataset.yaml for split-based inference")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--source", type=Path, default=None, help="Explicit image file or directory")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--name", default="fruit_predict")
    parser.add_argument("--save-conf", action="store_true")
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--exist-ok", action="store_true")
    return parser


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def load_dataset_yaml(path: Path) -> Dict[str, object]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid dataset yaml: {path}")
    return data


def resolve_source(args: argparse.Namespace) -> Tuple[Path, Path | None]:
    if args.source is not None:
        return args.source.resolve(), None
    if args.dataset_yaml is None:
        raise ValueError("Provide either --source or --dataset-yaml")
    data = load_dataset_yaml(args.dataset_yaml)
    root = Path(str(data.get("path", args.dataset_yaml.parent))).resolve()
    source = (root / str(data[args.split])).resolve()
    return source, root


def main() -> None:
    args = build_parser().parse_args()
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("Ultralytics is not available. Activate an environment with ultralytics first.") from exc

    source, dataset_root = resolve_source(args)
    config = {
        "model": args.model,
        "dataset_yaml": args.dataset_yaml,
        "split": args.split,
        "source": source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "save_conf": args.save_conf,
        "save_overlays": args.save_overlays,
        "exist_ok": args.exist_ok,
    }
    print(json.dumps(json_safe(config), indent=2))

    args.project.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    results = model.predict(
        source=str(source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=args.device,
        project=str(args.project),
        name=args.name,
        save=args.save_overlays,
        save_txt=True,
        save_conf=args.save_conf,
        exist_ok=args.exist_ok,
    )

    save_dir = Path(results[0].save_dir if results else args.project / args.name)
    labels_dir = save_dir / "labels"
    summary = {
        "model": str(args.model),
        "dataset_yaml": str(args.dataset_yaml) if args.dataset_yaml else "",
        "dataset_root": str(dataset_root) if dataset_root else "",
        "split": args.split,
        "source": str(source),
        "save_dir": str(save_dir),
        "labels_dir": str(labels_dir),
        "image_dir": str(source if source.is_dir() else source.parent),
        "prediction_count": len(results),
    }
    summary_path = save_dir / "fruit_yolo_predict_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"save_dir={save_dir}")
    print(f"labels_dir={labels_dir}")
    print(f"summary_json={summary_path}")


if __name__ == "__main__":
    main()
