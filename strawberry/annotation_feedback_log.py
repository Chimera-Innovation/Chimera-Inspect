#!/usr/bin/env python3
"""Append a single human feedback item into JSONL and optional CSV logs."""
from __future__ import annotations
import argparse, csv, json
from datetime import datetime, timezone
from pathlib import Path

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-jsonl', required=True, type=Path)
    p.add_argument('--output-csv', type=Path, default=None)
    p.add_argument('--image-id', required=True)
    p.add_argument('--roi-id', default='')
    p.add_argument('--task-type', required=True)
    p.add_argument('--original-prediction', default='')
    p.add_argument('--corrected-label', default='')
    p.add_argument('--severity', default='unknown')
    p.add_argument('--reviewer-note', default='')
    p.add_argument('--training-worthy', action='store_true')
    p.add_argument('--feedback-type', required=True)
    return p

def main() -> None:
    args = build_parser().parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    entry = {'image_id': args.image_id, 'roi_id': args.roi_id, 'task_type': args.task_type, 'original_prediction': args.original_prediction, 'corrected_label': args.corrected_label, 'severity': args.severity, 'reviewer_note': args.reviewer_note, 'training_worthy': bool(args.training_worthy), 'feedback_type': args.feedback_type, 'created_at': datetime.now(timezone.utc).replace(microsecond=0).isoformat()}
    with args.output_jsonl.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(entry, ensure_ascii=True) + '\n')
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not args.output_csv.exists()
        with args.output_csv.open('a', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entry.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(entry)
    print(entry)
if __name__ == '__main__':
    main()
