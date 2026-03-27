#!/usr/bin/env python3
"""Run cautious case-level reasoning in dry-run or live mode with schema validation."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Dict, List
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from artifact_paths import ImageArtifactPaths
from build_vllm_case_payload import build_case_payload, build_case_prompt, load_quality_map
from case_artifact_utils import selected_manifest_rows, write_json, write_jsonl
from reason.llava_client import LlavaClient, LlavaClientConfig, build_llava_client
from vllm_schema import default_case_response, validate_case_response

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-csv', required=True, type=Path)
    p.add_argument('--output-root', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--leaf-quality-csv', type=Path, default=None)
    p.add_argument('--settings-yaml', type=Path, default=Path('/mnt/d/Chimera-Inspect/config/settings.yaml'))
    p.add_argument('--batch-id', default=None)
    p.add_argument('--image-id-filter', default=None)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--use-qc-panel', action='store_true')
    p.add_argument('--request-format', choices=['openai_chat','ollama_generate'], default=None)
    p.add_argument('--endpoint-url', default=None)
    p.add_argument('--model-name', default=None)
    p.add_argument('--timeout-seconds', type=float, default=None)
    return p

def load_settings(path: Path) -> Dict[str, object]:
    return yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {}

def build_client(args: argparse.Namespace) -> LlavaClient:
    settings = load_settings(args.settings_yaml)
    if args.endpoint_url or args.model_name or args.request_format or args.timeout_seconds:
        cfg = LlavaClientConfig(endpoint_url=args.endpoint_url or settings.get('llava_endpoint_url'), timeout_seconds=float(args.timeout_seconds or settings.get('llava_timeout_seconds', 30.0)), mock_mode=bool(settings.get('llava_mock_mode', True)), request_format=str(args.request_format or settings.get('llava_request_format', 'openai_chat')), model_name=args.model_name or settings.get('llava_model_name'), api_key_env=str(settings.get('llava_api_key_env', 'LLAVA_API_KEY')))
        return LlavaClient(cfg)
    return build_llava_client(settings)

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quality_map = load_quality_map(args.leaf_quality_csv)
    client = build_client(args)
    results: List[Dict[str, object]] = []
    malformed = 0
    live_count = 0
    for row in selected_manifest_rows(args.manifest_csv, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit):
        paths = ImageArtifactPaths(args.output_root, row['image_id'], row['image_name'])
        payload = build_case_payload(row, paths, quality_row=quality_map.get(row['image_id']))
        prompt = build_case_prompt(payload)
        image_path = payload['qc_panel_path'] if args.use_qc_panel and Path(str(payload['qc_panel_path'])).exists() else row['image_path']
        case_dir = args.output_dir / 'cases' / row['image_id']
        case_dir.mkdir(parents=True, exist_ok=True)
        write_json(case_dir / 'payload.json', payload)
        (case_dir / 'prompt.txt').write_text(prompt, encoding='utf-8')
        if args.dry_run:
            raw_payload = {'mode': 'dry_run', 'image_path': image_path}
            response = default_case_response(row['image_id'])
            status = 'dry_run'
            validation_errors: List[str] = []
        else:
            live_count += 1
            result = client.analyze_region(str(image_path), prompt)
            raw_payload = result.raw_json
            response, validation_errors = validate_case_response(raw_payload, row['image_id'])
            status = 'complete' if result.called and not validation_errors else ('malformed' if result.called else 'failed')
            if status == 'malformed':
                malformed += 1
        if args.dry_run:
            response, validation_errors = validate_case_response(response, row['image_id'])
        write_json(case_dir / 'raw_response.json', raw_payload)
        write_json(case_dir / 'validated_response.json', response)
        if validation_errors:
            write_json(case_dir / 'malformed_response.json', {'raw': raw_payload, 'validation_errors': validation_errors})
        results.append({'image_id': row['image_id'], 'status': status, 'image_path': str(image_path), 'response': response, 'validation_errors': validation_errors, 'raw_response_path': str(case_dir / 'raw_response.json')})
    write_jsonl(args.output_dir / 'vllm_case_results.jsonl', results)
    summary = {'case_count': len(results), 'dry_run': bool(args.dry_run), 'live_count': live_count, 'malformed_count': malformed, 'results_jsonl': str(args.output_dir / 'vllm_case_results.jsonl')}
    write_json(args.output_dir / 'vllm_case_summary.json', summary)
    print(summary)
if __name__ == '__main__':
    main()
