#!/usr/bin/env python3
"""Export a human-review queue from flagged, weak-class, or high-risk cases."""
from __future__ import annotations
import argparse, csv
from pathlib import Path
from typing import Dict, List
from artifact_paths import ImageArtifactPaths
from build_vllm_case_payload import load_quality_map
from case_artifact_utils import load_case_sidecars, load_fruit_artifacts, load_leaf_artifacts, safe_float, selected_manifest_rows, top_leaf_anomaly, write_json, write_jsonl

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-csv', required=True, type=Path)
    p.add_argument('--output-root', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--leaf-quality-csv', type=Path, default=None)
    p.add_argument('--batch-id', default=None)
    p.add_argument('--image-id-filter', default=None)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--minority-classes', default='unripe_fruit,small_green,large_green')
    p.add_argument('--low-confidence-threshold', type=float, default=0.55)
    p.add_argument('--anomaly-threshold', type=float, default=0.35)
    p.add_argument('--high-risk-levels', default='high,review_recommended')
    return p

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quality_map = load_quality_map(args.leaf_quality_csv)
    minority = {x.strip() for x in args.minority_classes.split(',') if x.strip()}
    high_risk = {x.strip() for x in args.high_risk_levels.split(',') if x.strip()}
    review_rows: List[Dict[str, object]] = []
    for row in selected_manifest_rows(args.manifest_csv, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit):
        paths = ImageArtifactPaths(args.output_root, row['image_id'], row['image_name'])
        leaf = load_leaf_artifacts(paths)
        fruit = load_fruit_artifacts(paths)
        sidecars = load_case_sidecars(paths)
        quality_row = quality_map.get(row['image_id'], {})
        top_anom = top_leaf_anomaly(leaf['anomaly_by_roi'])
        reasons: List[str] = []
        minority_hits = sorted({str(item.get('class_name') or '') for item in fruit['fruit_rows'] if str(item.get('class_name') or '') in minority})
        if minority_hits:
            reasons.append('minority_class_detection')
        low_conf = [item for item in fruit['fruit_rows'] if safe_float(item.get('sam_score'), 1.0) < args.low_confidence_threshold]
        if low_conf:
            reasons.append('low_confidence_fruit_refinement')
        top_score = safe_float(top_anom.get('anomaly_score')) if top_anom else 0.0
        if top_score >= args.anomaly_threshold:
            reasons.append('top_leaf_anomaly')
        if quality_row.get('qc_flags'):
            reasons.append('qc_flagged')
        overall_risk = str((sidecars.get('vllm_summary') or {}).get('response', {}).get('overall_risk') or (sidecars.get('vllm_summary') or {}).get('overall_risk') or '')
        if overall_risk in high_risk:
            reasons.append('high_risk_vllm')
        if not reasons:
            continue
        review_rows.append({'image_id': row['image_id'], 'image_path': row['image_path'], 'qc_panel_path': str(paths.qc_dir / 'panel' / f"{Path(row['image_name']).stem}_qc.png"), 'review_reasons': '|'.join(reasons), 'recommended_review_reason': reasons[0], 'top_leaf_anomaly_score': round(top_score, 6), 'minority_classes_detected': '|'.join(minority_hits), 'low_confidence_fruit_count': len(low_conf), 'fruit_roi_count': len(fruit['fruit_rows']), 'leaf_roi_count': len(leaf['roi_rows']), 'qc_flags': quality_row.get('qc_flags', ''), 'vllm_overall_risk': overall_risk, 'roi_references': '|'.join([str(x.get('roi_id') or '') for x in fruit['fruit_rows'][:4]] + [str(x.get('roi_id') or '') for x in leaf['roi_rows'][:4]]), 'evidence_summary': f"fruit={len(fruit['fruit_rows'])}; leaf={len(leaf['roi_rows'])}; anomaly={round(top_score, 4)}"})
    review_rows.sort(key=lambda item: (len(str(item['review_reasons']).split('|')), float(item['top_leaf_anomaly_score'])), reverse=True)
    with (args.output_dir / 'review_queue.csv').open('w', encoding='utf-8', newline='') as handle:
        if review_rows:
            writer = csv.DictWriter(handle, fieldnames=list(review_rows[0].keys()))
            writer.writeheader(); writer.writerows(review_rows)
        else:
            handle.write('')
    write_jsonl(args.output_dir / 'review_queue.jsonl', review_rows)
    write_json(args.output_dir / 'review_panel_manifest.json', [{'image_id': r['image_id'], 'qc_panel_path': r['qc_panel_path']} for r in review_rows])
    summary = {'review_item_count': len(review_rows), 'reason_counts': {reason: sum(reason in str(row['review_reasons']).split('|') for row in review_rows) for reason in ['minority_class_detection','low_confidence_fruit_refinement','top_leaf_anomaly','qc_flagged','high_risk_vllm']}, 'review_queue_csv': str(args.output_dir / 'review_queue.csv')}
    write_json(args.output_dir / 'review_queue_summary.json', summary)
    print(summary)
if __name__ == '__main__':
    main()
