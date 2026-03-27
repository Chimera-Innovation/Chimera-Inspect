#!/usr/bin/env python3
"""Retry one failed stage by delegating to the full batch orchestrator."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["yolo", "sam", "leaf", "dino", "vllm", "qc"])
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    command = [sys.executable, str(Path(__file__).with_name("run_full_batch_pipeline.py")), "--manifest-csv", str(args.manifest_csv), "--output-root", str(args.output_root), "--stages", args.stage, "--retry-failed", "--skip-complete"]
    if args.batch_id:
        command.extend(["--batch-id", args.batch_id])
    if args.extra_args:
        extras = args.extra_args[1:] if args.extra_args[0] == "--" else args.extra_args
        command.extend(extras)
    print({"retry_command": command})
    result = subprocess.run(command, check=False)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
