#!/usr/bin/env python3
"""Summarize normalized training feedback counts and severities."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from case_artifact_utils import write_json

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feedback-jsonl', required=True, type=Path)
    p.add_argument('--output-json', type=Path, default=None)
    return p

def main() -> None:
    args = build_parser().parse_args()
    rows = [json.loads(line) for line in args.feedback_jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
    by_type = Counter(str(r.get('feedback_type') or 'other') for r in rows)
    by_severity = Counter(str(r.get('severity') or 'unknown') for r in rows)
    by_label = Counter(str(r.get('corrected_label') or '') for r in rows if r.get('corrected_label'))
    summary = {'feedback_count': len(rows), 'feedback_type_counts': dict(sorted(by_type.items())), 'severity_counts': dict(sorted(by_severity.items())), 'corrected_label_counts': dict(sorted(by_label.items()))}
    if args.output_json:
        write_json(args.output_json, summary)
    print(summary)
if __name__ == '__main__':
    main()
