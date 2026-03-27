#!/usr/bin/env python3
"""
Train a YOLO fruit and flower detector for strawberry imagery.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Path to dataset.yaml")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model checkpoint or model yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--name", default="fruit_yolo")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", default="false")
    parser.add_argument("--patience", type=int, default=20)
    return parser


def parse_cache(value: str):
    lowered = value.strip().lower()
    if lowered in {"false", "0", "no", "off"}:
        return False
    if lowered in {"true", "1", "yes", "on"}:
        return True
    return value


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def extract_metrics(metrics) -> Dict[str, object]:
    result: Dict[str, object] = {
        "precision": float(getattr(metrics.box, "mp", 0.0)),
        "recall": float(getattr(metrics.box, "mr", 0.0)),
        "map50": float(getattr(metrics.box, "map50", 0.0)),
        "map50_95": float(getattr(metrics.box, "map", 0.0)),
    }
    names = getattr(metrics, "names", {}) or {}
    if isinstance(names, list):
        names = {index: value for index, value in enumerate(names)}
    per_class = {}
    class_result = getattr(metrics.box, "class_result", None)
    if callable(class_result):
        for class_id, class_name in names.items():
            try:
                precision, recall, map50, map50_95 = class_result(int(class_id))
            except Exception:
                continue
            per_class[str(class_name)] = {
                "precision": float(precision),
                "recall": float(recall),
                "map50": float(map50),
                "map50_95": float(map50_95),
            }
    if per_class:
        result["per_class"] = per_class
    return result


def main() -> None:
    args = build_parser().parse_args()
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("Ultralytics is not available. Install or activate an environment with ultralytics first.") from exc

    config = {
        "data": args.data,
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "workers": args.workers,
        "cache": parse_cache(args.cache),
        "patience": args.patience,
    }
    print(json.dumps(json_safe(config), indent=2))

    args.project.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    train_results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
        workers=args.workers,
        cache=parse_cache(args.cache),
        patience=args.patience,
    )

    save_dir = Path(getattr(train_results, "save_dir", getattr(model.trainer, "save_dir", args.project / args.name)))
    best_path = Path(getattr(model.trainer, "best", save_dir / "weights" / "best.pt"))
    if not best_path.exists():
        best_path = save_dir / "weights" / "last.pt"

    validation_summary = {}
    if best_path.exists():
        best_model = YOLO(str(best_path))
        metrics = best_model.val(
            data=str(args.data),
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
        )
        validation_summary = extract_metrics(metrics)

    summary = {
        "config": json_safe(config),
        "save_dir": str(save_dir),
        "best_checkpoint": str(best_path),
        "results_csv": str(save_dir / "results.csv"),
        "validation": validation_summary,
    }
    summary_path = save_dir / "fruit_yolo_training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"save_dir={save_dir}")
    print(f"best_checkpoint={best_path}")
    print(f"results_csv={save_dir / 'results.csv'}")
    print(f"summary_json={summary_path}")


if __name__ == "__main__":
    main()
