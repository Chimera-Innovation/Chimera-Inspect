#!/usr/bin/env python3
"""
Summarize Ultralytics YOLO fruit detection training outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Optional


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    return parser


def load_latest_results_csv(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        return {}
    latest = rows[-1]
    result: Dict[str, float] = {}
    for key, value in latest.items():
        try:
            result[key] = float(value)
        except Exception:
            continue
    return result


def recommendation(metrics: Dict[str, float]) -> str:
    map50 = metrics.get("metrics/mAP50(B)", metrics.get("map50", 0.0))
    recall = metrics.get("metrics/recall(B)", metrics.get("recall", 0.0))
    if map50 >= 0.75 and recall >= 0.7:
        return "good enough for pilot"
    if map50 < 0.35:
        return "needs more data"
    if recall < 0.4:
        return "small-object issue likely"
    return "class imbalance likely"


def main() -> None:
    args = build_parser().parse_args()
    results_csv = args.run_dir / "results.csv"
    summary_json = args.run_dir / "fruit_yolo_training_summary.json"
    weights_dir = args.run_dir / "weights"
    best_checkpoint = weights_dir / "best.pt"
    if not best_checkpoint.exists():
        best_checkpoint = weights_dir / "last.pt"

    csv_metrics = load_latest_results_csv(results_csv)
    summary_data = json.loads(summary_json.read_text(encoding="utf-8")) if summary_json.exists() else {}
    validation = summary_data.get("validation", {}) if isinstance(summary_data, dict) else {}

    precision = validation.get("precision", csv_metrics.get("metrics/precision(B)", 0.0))
    recall = validation.get("recall", csv_metrics.get("metrics/recall(B)", 0.0))
    map50 = validation.get("map50", csv_metrics.get("metrics/mAP50(B)", 0.0))
    map50_95 = validation.get("map50_95", csv_metrics.get("metrics/mAP50-95(B)", 0.0))

    report = {
        "run_dir": str(args.run_dir),
        "best_checkpoint": str(best_checkpoint) if best_checkpoint.exists() else "",
        "results_csv": str(results_csv) if results_csv.exists() else "",
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map50_95": map50_95,
        "per_class": validation.get("per_class", {}),
        "recommendation": recommendation({
            "metrics/mAP50(B)": map50,
            "metrics/recall(B)": recall,
        }),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
