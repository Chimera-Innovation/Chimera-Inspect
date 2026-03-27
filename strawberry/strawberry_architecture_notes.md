# Strawberry Architecture Notes

## Clean Branch Boundary

### 1. Leaf Segmentation Branch
Inputs:
- full-frame strawberry RGB image

Outputs:
- leaf masks
- canopy structure signals
- morphology features
- early loss indicators

Primary scripts:
- `train_strawberry_seghead.py`
- `strawberry_seg_dataset.py`
- `leaf_morphology.py`
- `extract_leaf_sign_rois.py`

### 2. Fruit/Flower Refinement Branch
Inputs:
- YOLO fruit/flower detections
- SAM-refined masks and crops

Outputs:
- fruit and flower crop proposals
- crop-level refinement labels when available
- crop embeddings for later refinement or retrieval

Primary scripts:
- `coco_to_yolo_fruit_detect.py`
- `train_yolo_fruit.py`
- `predict_yolo_fruit.py`
- `refine_yolo_boxes_with_sam.py`
- `export_sam_refined_to_dino_manifest.py`
- `train_strawberry_dinov2_refiner.py`

### 3. Leaf-Sign DINO Branch
Inputs:
- leaf ROI crops derived from semantic leaf masks
- morphology-aware leaf ROI metadata

Outputs:
- leaf embeddings
- nearest-neighbor retrieval
- anomaly ranking
- later weakly supervised leaf stress classification

Primary scripts:
- `extract_leaf_sign_rois.py`
- `build_shared_dino_manifest.py`
- `dino_multitask_dataset.py`
- `train_dino_multitask.py`
- `leaf_retrieval_eval.py`

## Shared Encoder / Separate Head Concept
- One DINO encoder can serve both fruit/flower refinement and leaf-sign analysis.
- Fruit/flower refinement should keep a supervised classification head when labels exist.
- Leaf-sign analysis should start with an embedding projection head and retrieval/anomaly workflow.
- Leaf stress should not be forced into a hard classifier before labels are trustworthy.

## Why Leaf Stress Starts With Embeddings
- Strong leaf stress labels do not yet exist.
- Retrieval and anomaly ranking can still surface useful operational intel.
- Morphology metadata can travel with the embeddings and support later weak supervision.
- This keeps the leaf path useful immediately without overclaiming classification confidence.

## Shared Manifest Contract
Each ROI entry in the shared DINO manifest should carry:
- `roi_id`
- `task_type`
- `source_branch`
- `image_path`
- `tight_crop_path`
- `context_crop_path`
- `mask_path`
- `class_label` optional
- `bbox`
- `area`
- `split`
- `morphology_features` optional
- `metadata_json` optional

## Integration Rules
- Leaf segmentation should not depend on YOLO internals.
- Fruit/flower refinement should not be entangled with the leaf trainer.
- Shared DINO code should operate on manifests and ROI crops, not raw full-frame assumptions.
- Task-specific behavior belongs in task heads and retrieval helpers, not in the segmentation or YOLO trainers.
