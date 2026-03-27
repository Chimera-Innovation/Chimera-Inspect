# Leaf-Sign Baseline Report

## Inspected
- Semantic masks: `semantic_full/masks`
- Class map: `semantic_full/reports/class_map.json`
- Existing ROI export: `extract_leaf_sign_rois.py`, `leaf_sign_smoke_export/leaf_roi_manifest.csv`
- Morphology: `leaf_morphology.py`
- Shared manifest path: `build_shared_dino_manifest.py`
- Reusable loader: `dino_multitask_dataset.py`
- Existing leaf retrieval helper: `leaf_retrieval_eval.py`
- Existing preview utility: fruit-only `preview_yolo_fruit_labels.py`

## Baseline Summary
- Leaf masks come from semantic segmentation outputs in `semantic_full/masks`.
- The current class map already identifies leaf reliably: `leaf -> 10`.
- Existing connected-component export is already usable as a first-pass leaf ROI contract.
- Prior smoke export produced leaf ROIs at scale, so masks are not too noisy to begin exporting.
- Some leaves may still be merged because the source is semantic segmentation, but this is a filtering problem, not a segmentation rewrite problem.
- Current morphology code already covers area, perimeter, aspect ratio, solidity, extent, convex hull ratio, eccentricity, contour roughness, and circularity.
- Current code does not yet compute mask-aware leaf color statistics, texture proxies, patch/spot candidate regions, or anomaly-oriented leaf embeddings.
- The shared DINO manifest schema is structurally capable of carrying leaf rows, but the current dedicated leaf task path is incomplete and still named around `leaf_stress` in shared multitask scaffolding.

## Keep / Extend / Add-New
- Keep: semantic segmentation as the structural source.
- Keep: existing `extract_leaf_sign_rois.py` as the leaf ROI insertion point.
- Keep: `leaf_morphology.py` contour logic as the base morphology helper.
- Keep: fruit pipeline untouched.
- Extend: the ROI exporter metadata contract with explicit `task_type=leaf_sign` and leaf-sign aliases.
- Add new: mask-aware feature extraction for color, texture, patchiness, and subtle deviation signals.
- Add new: patch candidate extraction inside leaf masks.
- Add new: dedicated leaf-sign manifest, DINO scaffold, retrieval/anomaly helper, and QA preview utility.

## Exact Insertion Points
- ROI export boundary: `extract_leaf_sign_rois.py`
- Shape feature base: `leaf_morphology.py`
- Semantic class resolution and padding helpers: `strawberry_seg_dataset.py`
- Shared future learning compatibility: `build_shared_dino_manifest.py` and `dino_multitask_dataset.py`
- Existing retrieval baseline to adapt: `leaf_retrieval_eval.py`
- New first-class leaf-sign branch modules should remain parallel to the fruit path under `strawberry/`

## Decision
- Do not rewrite segmentation.
- Do not touch the working YOLO -> SAM -> DINO fruit branch.
- Build a parallel leaf-sign branch from semantic masks through:
  1. leaf ROI export
  2. interpretable leaf-sign features
  3. patch candidate generation
  4. dedicated manifest
  5. embedding/anomaly scaffold
  6. retrieval and QA preview
