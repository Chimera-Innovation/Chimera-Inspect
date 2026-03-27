#!/usr/bin/env python3
"""Build a balanced fruit DINO manifest from existing ROI manifests or batch artifacts."""
from __future__ import annotations
import argparse, random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List
from artifact_paths import ImageArtifactPaths
from case_artifact_utils import load_csv_rows, selected_manifest_rows, write_csv_rows, write_json, write_jsonl

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roi-manifest', type=Path, default=None)
    p.add_argument('--manifest-csv', type=Path, default=None)
    p.add_argument('--output-root', type=Path, default=None)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--batch-id', default=None)
    p.add_argument('--image-id-filter', default=None)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--minority-classes', default='unripe_fruit,small_green,large_green')
    p.add_argument('--dominant-classes', default='flower')
    p.add_argument('--dominant-class-cap', type=int, default=None)
    p.add_argument('--minority-target-count', type=int, default=None)
    p.add_argument('--class-weight-mode', choices=['none','inverse','sqrt_inverse'], default='inverse')
    p.add_argument('--seed', type=int, default=13)
    return p

def gather_rows(args: argparse.Namespace) -> List[Dict[str, object]]:
    if args.roi_manifest:
        return [dict(r) for r in load_csv_rows(args.roi_manifest)]
    if args.manifest_csv and args.output_root:
        rows = []
        for item in selected_manifest_rows(args.manifest_csv, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit):
            paths = ImageArtifactPaths(args.output_root, item['image_id'], item['image_name'])
            rows.extend(load_csv_rows(paths.dino_dir / 'fruit_manifest' / 'dinov2_roi_manifest.csv'))
        return rows
    raise ValueError('Provide --roi-manifest or --manifest-csv with --output-root')

def compute_weights(counts: Dict[str, int], mode: str) -> Dict[str, float]:
    if mode == 'none':
        return {k: 1.0 for k in counts}
    weights = {}
    for k, v in counts.items():
        denom = max(1, int(v))
        weights[k] = 1.0 / denom if mode == 'inverse' else 1.0 / (denom ** 0.5)
    top = max(weights.values()) if weights else 1.0
    return {k: round(v / top, 6) for k, v in weights.items()}

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    source_rows = gather_rows(args)
    minority = {x.strip() for x in args.minority_classes.split(',') if x.strip()}
    dominant = {x.strip() for x in args.dominant_classes.split(',') if x.strip()}
    raw_counts = Counter(str(r.get('class_name') or '') for r in source_rows)
    grouped = defaultdict(list)
    for row in source_rows:
        grouped[str(row.get('class_name') or '')].append(dict(row))
    capped_rows = []
    for class_name, rows in grouped.items():
        items = list(rows)
        rng.shuffle(items)
        if args.dominant_class_cap is not None and class_name in dominant and len(items) > args.dominant_class_cap:
            items = items[:args.dominant_class_cap]
        capped_rows.extend(items)
    capped_counts = Counter(str(r.get('class_name') or '') for r in capped_rows)
    non_dominant_counts = [count for name, count in capped_counts.items() if name not in dominant]
    target = args.minority_target_count if args.minority_target_count is not None else (max(non_dominant_counts) if non_dominant_counts else max(capped_counts.values(), default=0))
    grouped_capped = defaultdict(list)
    for row in capped_rows:
        grouped_capped[str(row.get('class_name') or '')].append(dict(row))
    balanced_rows = []
    for class_name, rows in grouped_capped.items():
        for idx, row in enumerate(rows):
            row['sampling_strategy'] = 'original'
            row['balanced_repeat_index'] = 0
            row['source_row_index'] = idx
            balanced_rows.append(row)
        if class_name in minority and rows and len(rows) < target:
            for repeat in range(target - len(rows)):
                row = dict(rng.choice(rows))
                row['sampling_strategy'] = 'oversampled_minority'
                row['balanced_repeat_index'] = repeat + 1
                row['source_row_index'] = repeat % len(rows)
                balanced_rows.append(row)
    effective = Counter(str(r.get('class_name') or '') for r in balanced_rows)
    weights = compute_weights(effective, args.class_weight_mode)
    for row in balanced_rows:
        row['sample_weight'] = weights.get(str(row.get('class_name') or ''), 1.0)
    write_csv_rows(args.output_dir / 'balanced_dino_manifest.csv', balanced_rows)
    write_jsonl(args.output_dir / 'balanced_dino_manifest.jsonl', balanced_rows)
    summary = {
        'input_rows': len(source_rows),
        'raw_class_counts': dict(sorted(raw_counts.items())),
        'capped_class_counts': dict(sorted(capped_counts.items())),
        'effective_sampled_class_counts': dict(sorted(effective.items())),
        'minority_classes': sorted(minority),
        'dominant_classes': sorted(dominant),
        'dominant_class_cap': args.dominant_class_cap,
        'minority_target_count': target,
        'class_weight_mode': args.class_weight_mode,
        'class_weights': weights,
        'balanced_manifest_csv': str(args.output_dir / 'balanced_dino_manifest.csv'),
    }
    write_json(args.output_dir / 'balanced_dino_manifest_summary.json', summary)
    print(summary)
if __name__ == '__main__':
    main()
