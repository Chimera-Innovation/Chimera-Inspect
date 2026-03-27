#!/usr/bin/env python3
"""Build structured per-image case payloads for cautious vLLM reasoning."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from typing import Dict, List
from artifact_paths import ImageArtifactPaths
from case_artifact_utils import feature_subset, load_case_sidecars, load_fruit_artifacts, load_leaf_artifacts, safe_float, selected_manifest_rows, top_leaf_anomaly, write_json, write_jsonl

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-csv', required=True, type=Path)
    p.add_argument('--output-root', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--leaf-quality-csv', type=Path, default=None)
    p.add_argument('--batch-id', default=None)
    p.add_argument('--image-id-filter', default=None)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--max-leaf-findings', type=int, default=6)
    p.add_argument('--max-fruit-findings', type=int, default=8)
    p.add_argument('--write-prompts', action='store_true')
    return p

def load_quality_map(path: Path | None) -> Dict[str, Dict[str, str]]:
    if path is None or not path.exists():
        return {}
    with path.open('r', encoding='utf-8', newline='') as handle:
        return {row['image_id']: dict(row) for row in csv.DictReader(handle)}

def build_case_payload(row: Dict[str, str], paths: ImageArtifactPaths, quality_row: Dict[str, str] | None = None, max_leaf_findings: int = 6, max_fruit_findings: int = 8) -> Dict[str, object]:
    leaf = load_leaf_artifacts(paths)
    fruit = load_fruit_artifacts(paths)
    sidecars = load_case_sidecars(paths)
    top_anom = top_leaf_anomaly(leaf['anomaly_by_roi'])
    leaf_items = []
    for roi_row in leaf['roi_rows'][:max_leaf_findings]:
        roi_id = str(roi_row.get('roi_id') or '')
        leaf_items.append({'roi_id': roi_id, 'bbox_xyxy': roi_row.get('bbox_xyxy'), 'pixel_area': roi_row.get('pixel_area') or roi_row.get('area'), 'patch_count': len(leaf['patches_by_roi'].get(roi_id, [])), 'anomaly_score': (leaf['anomaly_by_roi'].get(roi_id) or {}).get('anomaly_score'), 'feature_summary': feature_subset(leaf['feature_by_roi'].get(roi_id)), 'overlay_path': roi_row.get('overlay_path'), 'mask_path': roi_row.get('mask_path')})
    fruit_items = []
    for fruit_row in fruit['fruit_rows'][:max_fruit_findings]:
        fruit_items.append({'roi_id': fruit_row.get('roi_id'), 'class_name': fruit_row.get('class_name'), 'sam_score': fruit_row.get('sam_score'), 'bbox_xyxy': [fruit_row.get('bbox_left'), fruit_row.get('bbox_top'), fruit_row.get('bbox_right'), fruit_row.get('bbox_bottom')], 'overlay_path': fruit_row.get('overlay_path')})
    qc_flags = []
    if quality_row and quality_row.get('qc_flags'):
        qc_flags.extend([x for x in str(quality_row.get('qc_flags')).split('|') if x])
    return {
        'image_id': row['image_id'], 'image_name': row['image_name'], 'batch_id': row['batch_id'], 'image_path': row['image_path'],
        'qc_panel_path': str(paths.qc_dir / 'panel' / f"{Path(row['image_name']).stem}_qc.png"),
        'fruit_findings': fruit_items,
        'leaf_findings': leaf_items,
        'top_leaf_anomaly': {'roi_id': top_anom.get('roi_id'), 'anomaly_score': top_anom.get('anomaly_score'), 'nearest_neighbors': top_anom.get('nearest_neighbors', [])} if top_anom else {},
        'fruit_summary': {'fruit_roi_count': len(fruit['fruit_rows']), 'fruit_classes_detected': sorted({str(x.get('class_name') or '') for x in fruit['fruit_rows'] if x.get('class_name')}), 'sam_refined_instances': (fruit['sam_summary'] or {}).get('refined_instances', 0)},
        'leaf_summary': {'leaf_roi_count': len(leaf['roi_rows']), 'feature_row_count': len(leaf['feature_rows']), 'patch_candidate_count': len(leaf['patch_rows']), 'top_leaf_anomaly_score': safe_float(top_anom.get('anomaly_score')) if top_anom else 0.0},
        'qc_flags': sorted(set(qc_flags)),
        'evidence_refs': {'yolo_summary': str(paths.summary_path('yolo')), 'sam_summary': str(paths.summary_path('sam')), 'leaf_summary': str(paths.summary_path('leaf')), 'dino_summary': str(paths.summary_path('dino')), 'qc_summary': str(paths.summary_path('qc')), 'existing_vllm_summary': str(paths.summary_path('vllm')) if sidecars['vllm_summary'] else ''},
    }

def build_case_prompt(payload: Dict[str, object]) -> str:
    return ('You are reviewing one strawberry image case. Return only valid JSON with keys '\
            '"image_id", "leaf_assessment", "fruit_assessment", "overall_risk", '\
            '"recommended_action", and "uncertainty_notes".\n'
            f"image_id: {payload['image_id']}\n"
            f"fruit_summary: {json.dumps(payload['fruit_summary'], ensure_ascii=True)}\n"
            f"leaf_summary: {json.dumps(payload['leaf_summary'], ensure_ascii=True)}\n"
            f"qc_flags: {json.dumps(payload['qc_flags'], ensure_ascii=True)}\n"
            'Rules:\n- Stay evidence-bound.\n- Use cautious language like possible, X-like, uncertain, or review recommended.\n- Do not make a definitive disease diagnosis.\n- If evidence is weak, say that explicitly.\n')

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quality_map = load_quality_map(args.leaf_quality_csv)
    payloads = []
    for row in selected_manifest_rows(args.manifest_csv, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit):
        paths = ImageArtifactPaths(args.output_root, row['image_id'], row['image_name'])
        payload = build_case_payload(row, paths, quality_row=quality_map.get(row['image_id']), max_leaf_findings=args.max_leaf_findings, max_fruit_findings=args.max_fruit_findings)
        payloads.append(payload)
        write_json(args.output_dir / 'payloads' / f"{row['image_id']}.json", payload)
        if args.write_prompts:
            (args.output_dir / 'prompts').mkdir(parents=True, exist_ok=True)
            (args.output_dir / 'prompts' / f"{row['image_id']}.txt").write_text(build_case_prompt(payload), encoding='utf-8')
    write_jsonl(args.output_dir / 'case_payloads.jsonl', payloads)
    write_json(args.output_dir / 'case_payload_index.json', {'payload_count': len(payloads), 'payload_jsonl': str(args.output_dir / 'case_payloads.jsonl')})
    print({'payload_count': len(payloads), 'payload_jsonl': str(args.output_dir / 'case_payloads.jsonl')})
if __name__ == '__main__':
    main()
