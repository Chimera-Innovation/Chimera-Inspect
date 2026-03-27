#!/usr/bin/env python3
"""Validation harness for leaf quality, class balance, reasoning, review, and feedback tools."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
from typing import Dict, List
from case_artifact_utils import write_json
ROOT = Path(__file__).resolve().parent

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-csv', required=True, type=Path)
    p.add_argument('--output-root', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--subset', type=int, default=None)
    return p

def run_step(name: str, command: List[str], cwd: Path) -> Dict[str, object]:
    result = subprocess.run(command, cwd=str(cwd), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    return {'name': name, 'return_code': result.returncode, 'command': command, 'stdout': result.stdout}

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subset = args.subset or (10 if args.smoke else 50)
    steps: List[Dict[str, object]] = []
    quality_dir = args.output_dir / 'leaf_quality'
    steps.append(run_step('leaf_quality_summary', [sys.executable, str(ROOT / 'summarize_leaf_signal_quality.py'), '--manifest-csv', str(args.manifest_csv), '--output-root', str(args.output_root), '--output-dir', str(quality_dir), '--limit', str(subset)], ROOT))
    steps.append(run_step('leaf_quality_preview', [sys.executable, str(ROOT / 'preview_leaf_signal_quality.py'), '--manifest-csv', str(args.manifest_csv), '--output-root', str(args.output_root), '--quality-csv', str(quality_dir / 'leaf_signal_quality_by_image.csv'), '--output-dir', str(quality_dir / 'previews'), '--limit', str(min(12, subset)), '--flagged-only'], ROOT))
    balance_dir = args.output_dir / 'class_balance'
    steps.append(run_step('build_balanced_manifest', [sys.executable, str(ROOT / 'build_balanced_dino_manifest.py'), '--manifest-csv', str(args.manifest_csv), '--output-root', str(args.output_root), '--output-dir', str(balance_dir), '--limit', str(subset)], ROOT))
    steps.append(run_step('summarize_class_balance', [sys.executable, str(ROOT / 'summarize_class_balance.py'), '--balanced-manifest', str(balance_dir / 'balanced_dino_manifest.csv'), '--output-dir', str(balance_dir)], ROOT))
    vllm_dir = args.output_dir / 'vllm'
    steps.append(run_step('build_vllm_payloads', [sys.executable, str(ROOT / 'build_vllm_case_payload.py'), '--manifest-csv', str(args.manifest_csv), '--output-root', str(args.output_root), '--output-dir', str(vllm_dir / 'payloads'), '--leaf-quality-csv', str(quality_dir / 'leaf_signal_quality_by_image.csv'), '--limit', str(min(3, subset)), '--write-prompts'], ROOT))
    steps.append(run_step('run_vllm_dry_run', [sys.executable, str(ROOT / 'run_vllm_case_summary.py'), '--manifest-csv', str(args.manifest_csv), '--output-root', str(args.output_root), '--output-dir', str(vllm_dir / 'results'), '--leaf-quality-csv', str(quality_dir / 'leaf_signal_quality_by_image.csv'), '--limit', str(min(3, subset)), '--dry-run'], ROOT))
    review_dir = args.output_dir / 'review'
    steps.append(run_step('export_review_queue', [sys.executable, str(ROOT / 'export_review_queue.py'), '--manifest-csv', str(args.manifest_csv), '--output-root', str(args.output_root), '--output-dir', str(review_dir), '--leaf-quality-csv', str(quality_dir / 'leaf_signal_quality_by_image.csv'), '--limit', str(subset)], ROOT))
    steps.append(run_step('summarize_review_queue', [sys.executable, str(ROOT / 'summarize_review_queue.py'), '--review-queue-csv', str(review_dir / 'review_queue.csv'), '--output-json', str(review_dir / 'review_queue_summary_checked.json')], ROOT))
    feedback_dir = args.output_dir / 'feedback'; feedback_dir.mkdir(parents=True, exist_ok=True)
    synthetic_feedback = feedback_dir / 'synthetic_feedback.jsonl'
    synthetic_feedback.write_text(json.dumps({'image_id': 'synthetic_image', 'roi_id': 'synthetic_roi', 'task_type': 'fruit', 'original_prediction': 'flower', 'corrected_label': 'small_green', 'severity': 'medium', 'reviewer_note': 'synthetic validation item', 'training_worthy': True, 'feedback_type': 'fruit_class_fix'}) + '\n', encoding='utf-8')
    steps.append(run_step('ingest_feedback', [sys.executable, str(ROOT / 'ingest_review_feedback.py'), '--feedback-file', str(synthetic_feedback), '--output-dir', str(feedback_dir / 'ingested')], ROOT))
    steps.append(run_step('summarize_feedback', [sys.executable, str(ROOT / 'summarize_training_feedback.py'), '--feedback-jsonl', str(feedback_dir / 'ingested' / 'normalized_feedback.jsonl'), '--output-json', str(feedback_dir / 'feedback_summary_checked.json')], ROOT))
    passed = [step for step in steps if step['return_code'] == 0]
    summary = {'subset': subset, 'step_count': len(steps), 'passed_count': len(passed), 'failed_steps': [step['name'] for step in steps if step['return_code'] != 0], 'outputs_checked': {'leaf_signal_quality_summary': str(quality_dir / 'leaf_signal_quality_summary.json'), 'class_balance_summary': str(balance_dir / 'class_balance_summary.json'), 'vllm_case_summary': str(vllm_dir / 'results' / 'vllm_case_summary.json'), 'review_queue_summary': str(review_dir / 'review_queue_summary.json'), 'training_feedback_summary': str(feedback_dir / 'ingested' / 'training_feedback_summary.json')}}
    write_json(args.output_dir / 'validation_summary.json', {'summary': summary, 'steps': steps})
    lines = ['# Validation Summary', '', f'- subset: {subset}', f'- passed: {len(passed)}/{len(steps)}']
    for step in steps:
        lines.append(f"- {step['name']}: {'PASS' if step['return_code'] == 0 else 'FAIL'}")
    (args.output_dir / 'validation_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(summary)
if __name__ == '__main__':
    main()
