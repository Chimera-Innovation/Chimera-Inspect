#!/usr/bin/env python3
"""Summarize manifest status counts and bottlenecks."""

from __future__ import annotations

import argparse
from pathlib import Path

from batch_utils import normalize_manifest_row, read_manifest_rows, summarize_all_status, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    summary = summarize_all_status(rows)
    if args.output_json:
        write_json(args.output_json, summary)
    print(summary)


if __name__ == "__main__":
    main()
