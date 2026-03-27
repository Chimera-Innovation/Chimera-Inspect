#!/usr/bin/env python3
"""Normalize review feedback and convert training-worthy items into future training queues."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path
from typing import Dict, List
from case_artifact_utils import write_csv_rows, write_json, write_jsonl

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feedback-file', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    return p

def load_feedback(path: Path) -> List[Dict[str, object]]:
    if path.suffix.lower() == '.jsonl':
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    with path.open('r', encoding='utf-8', newline='') as handle:
        return [dict(row) for row in csv.DictReader(handle)]

def as_bool(value: object) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in {'1','true','yes','y'}

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_feedback(args.feedback_file)
    normalized: List[Dict[str, object]] = []
    dino_items: List[Dict[str, object]] = []
    leaf_items: List[Dict[str, object]] = []
    approved: List[Dict[str, object]] = []
    counts = Counter()
    for row in rows:
        item = {'image_id': str(row.get('image_id') or ''), 'roi_id': str(row.get('roi_id') or ''), 'task_type': str(row.get('task_type') or ''), 'original_prediction': str(row.get('original_prediction') or ''), 'corrected_label': str(row.get('corrected_label') or ''), 'severity': str(row.get('severity') or 'unknown'), 'reviewer_note': str(row.get('reviewer_note') or ''), 'training_worthy': as_bool(row.get('training_worthy')), 'feedback_type': str(row.get('feedback_type') or 'other')}
        normalized.append(item)
        counts[item['feedback_type']] += 1
        if item['training_worthy']:
            if item['feedback_type'] == 'fruit_class_fix':
                dino_items.append(item)
            elif item['feedback_type'] in {'leaf_issue_fix','patch_fix','qc_fix','other'}:
                leaf_items.append(item)
        approved.append({'image_id': item['image_id'], 'roi_id': item['roi_id'], 'feedback_type': item['feedback_type']})
    write_jsonl(args.output_dir / 'normalized_feedback.jsonl', normalized)
    write_csv_rows(args.output_dir / 'normalized_feedback.csv', normalized)
    write_jsonl(args.output_dir / 'future_dino_training_items.jsonl', dino_items)
    write_jsonl(args.output_dir / 'future_leaf_sign_examples.jsonl', leaf_items)
    write_jsonl(args.output_dir / 'review_approved_case_refs.jsonl', approved)
    summary = {'feedback_count': len(normalized), 'feedback_type_counts': dict(sorted(counts.items())), 'dino_training_item_count': len(dino_items), 'leaf_training_item_count': len(leaf_items)}
    write_json(args.output_dir / 'training_feedback_summary.json', summary)
    print(summary)
if __name__ == '__main__':
    main()
