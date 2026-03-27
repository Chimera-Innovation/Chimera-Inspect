#!/usr/bin/env python3
"""Summarize raw/effective class balance and per-class training metrics."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from typing import Dict, List
from case_artifact_utils import load_csv_rows, write_csv_rows, write_json
from strawberry_roi_dataset import DEFAULT_ROI_CLASS_NAMES

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roi-manifest', type=Path, default=None)
    p.add_argument('--balanced-manifest', type=Path, default=None)
    p.add_argument('--metrics-json', type=Path, default=None)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--weak-classes', default='unripe_fruit,small_green,large_green')
    return p

def compute_f1(p: float, r: float) -> float:
    return 0.0 if p + r <= 0.0 else 2.0 * p * r / (p + r)

def metric_rows(metrics: Dict[str, object], class_names: List[str]) -> List[Dict[str, object]]:
    epochs = metrics.get('epochs') or []
    last = epochs[-1] if epochs else {}
    matrix = last.get('confusion_matrix') or [[0 for _ in class_names] for _ in class_names]
    pmap = dict(last.get('per_class_precision') or {})
    rmap = dict(last.get('per_class_recall') or {})
    rows = []
    for idx, class_name in enumerate(class_names):
        support = int(sum(matrix[idx])) if idx < len(matrix) else 0
        precision = float(pmap.get(class_name, 0.0))
        recall = float(rmap.get(class_name, 0.0))
        rows.append({'class_name': class_name, 'support': support, 'precision': round(precision, 6), 'recall': round(recall, 6), 'f1': round(compute_f1(precision, recall), 6)})
    return rows

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    weak = [x.strip() for x in args.weak_classes.split(',') if x.strip()]
    raw_rows = load_csv_rows(args.roi_manifest) if args.roi_manifest else []
    balanced_rows = load_csv_rows(args.balanced_manifest) if args.balanced_manifest else []
    raw_counts = Counter(str(r.get('class_name') or '') for r in raw_rows)
    effective = Counter(str(r.get('class_name') or '') for r in balanced_rows)
    metrics = json.loads(args.metrics_json.read_text(encoding='utf-8')) if args.metrics_json and args.metrics_json.exists() else {}
    class_names = list(dict.fromkeys((metrics.get('class_names') or []) + list(DEFAULT_ROI_CLASS_NAMES)))
    for name in list(raw_counts) + list(effective):
        if name not in class_names:
            class_names.append(name)
    rows = metric_rows(metrics, class_names) if metrics else [{'class_name': c, 'support': int(raw_counts.get(c, 0)), 'precision': 0.0, 'recall': 0.0, 'f1': 0.0} for c in class_names]
    macro_f1 = round(sum(float(r['f1']) for r in rows) / max(1, len(rows)), 6)
    out_rows = []
    for row in rows:
        c = str(row['class_name'])
        out_rows.append({'class_name': c, 'raw_count': int(raw_counts.get(c, 0)), 'effective_sampled_count': int(effective.get(c, 0)), 'support': int(row['support']), 'precision': row['precision'], 'recall': row['recall'], 'f1': row['f1'], 'is_weak_class': c in weak})
    write_csv_rows(args.output_dir / 'class_balance_per_class.csv', out_rows)
    summary = {
        'weak_classes': weak,
        'raw_class_counts': dict(sorted(raw_counts.items())),
        'effective_sampled_class_counts': dict(sorted(effective.items())),
        'accuracy': float(((metrics.get('epochs') or [{}])[-1]).get('accuracy', 0.0)) if metrics else 0.0,
        'macro_precision': float(((metrics.get('epochs') or [{}])[-1]).get('macro_precision', 0.0)) if metrics else 0.0,
        'macro_recall': float(((metrics.get('epochs') or [{}])[-1]).get('macro_recall', 0.0)) if metrics else 0.0,
        'macro_f1': macro_f1,
        'confusion_matrix': ((metrics.get('epochs') or [{}])[-1]).get('confusion_matrix', []) if metrics else [],
        'per_class_csv': str(args.output_dir / 'class_balance_per_class.csv'),
    }
    write_json(args.output_dir / 'class_balance_summary.json', summary)
    print(summary)
if __name__ == '__main__':
    main()
