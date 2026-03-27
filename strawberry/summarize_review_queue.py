#!/usr/bin/env python3
"""Summarize exported review queue counts and reasons."""
from __future__ import annotations
import argparse, csv
from collections import Counter
from pathlib import Path
from case_artifact_utils import write_json

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review-queue-csv', required=True, type=Path)
    p.add_argument('--output-json', type=Path, default=None)
    return p

def main() -> None:
    args = build_parser().parse_args()
    with args.review_queue_csv.open('r', encoding='utf-8', newline='') as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    reasons = Counter()
    for row in rows:
        for reason in str(row.get('review_reasons') or '').split('|'):
            if reason:
                reasons[reason] += 1
    summary = {'review_item_count': len(rows), 'reason_counts': dict(sorted(reasons.items()))}
    if args.output_json:
        write_json(args.output_json, summary)
    print(summary)
if __name__ == '__main__':
    main()
