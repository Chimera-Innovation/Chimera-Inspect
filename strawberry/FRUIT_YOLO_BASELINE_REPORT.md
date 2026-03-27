# Strawberry Fruit YOLO Baseline

## Inspection Summary
- Keep the current leaf segmentation and morphology stack intact.
- Extend the current ROI crop path only as later DINOv2 refinement support.
- Add a new YOLO fruit/flower detection branch as separate tooling.

## What Already Exists
- Semantic masks: `semantic_full/masks` with 500 generated label maps.
- Preview overlays: `semantic_full/previews` with 500 human-checkable overlays.
- Class map: `semantic_full/reports/class_map.json`.
- ROI extraction:
  - `extract_strawberry_rois.py` extracts leaf + fruit crops from semantic masks.
  - `extract_fruit_rois.py` extracts fruit/flower connected-component crops with tight and context variants.
- ROI classifier scaffolding:
  - `strawberry_roi_dataset.py`
  - `train_strawberry_roi_classifier.py`
  - `train_strawberry_dinov2_head_stub.py`

## COCO Baseline Truth
- Images: 500
- Annotations: 3466
- All annotations already contain bounding boxes.
- All annotations also contain segmentation.
- The target fruit/flower detector classes map cleanly from COCO categories.

## Keep / Extend / Add New
- Keep:
  - `train_strawberry_seghead.py`
  - `strawberry_seg_dataset.py`
  - `leaf_morphology.py`
- Extend later:
  - `extract_fruit_rois.py` and the ROI classifier stack for DINOv2 refinement.
- Add new:
  - `fruit_yolo_class_map.json`
  - `coco_to_yolo_fruit_detect.py`
  - `preview_yolo_fruit_labels.py`
  - `train_yolo_fruit.py`
  - `summarize_yolo_fruit_results.py`
  - `strawberry_architecture_notes.md`

## Decision
- Dense segmentation remains the leaf branch.
- YOLO detection becomes the fruit/flower instance branch.
- ROI crop refinement remains a later, modular stage fed by detector crops.
