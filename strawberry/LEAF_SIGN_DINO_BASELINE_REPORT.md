# Leaf-Sign DINO Baseline Report

## What Already Exists
- Leaf semantic masks already exist under `semantic_full/masks`.
- Leaf preview images already exist under `semantic_full/previews`.
- The class map already defines `leaf -> 10` in `semantic_full/reports/class_map.json`.
- Shared connected-component and crop geometry helpers already exist in `strawberry_seg_dataset.py`:
  - `load_class_map`
  - `connected_component_boxes`
  - `padded_square_box`
- A leaf morphology feature extractor already exists in `leaf_morphology.py`.
- Sample morphology outputs already exist in `smoke_output/leaf_morphology/leaf_features.csv` and `.json`.
- Fruit/flower DINO-ready manifests already exist from the YOLO -> SAM path.

## Determinations
- Leaf regions are directly extractable from current semantic masks.
- Connected leaf components are already easy to recover from the leaf class in the masks.
- Morphology schema is already defined and reusable:
  - `area`
  - `perimeter`
  - `aspect_ratio`
  - `solidity`
  - `extent`
  - `convex_hull_area_ratio`
  - `eccentricity`
  - `contour_roughness`
  - `circularity`
- The current fruit/flower manifest already contains reusable DINO-facing fields:
  - ROI identifiers
  - crop paths
  - mask paths
  - bbox coordinates
  - area
  - metadata and source paths
- There is not yet a clean shared manifest that can hold both fruit/flower refinement samples and leaf-stress samples.
- There is not yet a leaf ROI exporter dedicated to DINO/retrieval use.

## Keep / Extend / Add-New Decisions
- Keep:
  - leaf segmentation branch
  - YOLO -> SAM fruit/flower refinement branch
  - existing fruit DINO export path
- Extend:
  - leaf ROI extraction using the current semantic masks
  - ROI metadata so morphology fields can travel with leaf ROIs
  - DINO training so one encoder can serve multiple tasks
- Add new:
  - `extract_leaf_sign_rois.py`
  - `build_shared_dino_manifest.py`
  - `dino_multitask_dataset.py`
  - `train_dino_multitask.py`
  - `leaf_retrieval_eval.py`

## Operational Truth
- Leaf stress should start as embeddings + retrieval + anomaly ranking, not hard classification.
- Fruit/flower DINO refinement remains a separate supervised task.
- A shared manifest and shared encoder are useful, but task heads must stay separate.
