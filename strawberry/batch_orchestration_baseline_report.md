# Batch Orchestration Baseline

## Inspected stages

- `predict_yolo_fruit.py`
  - Reusable directly.
  - Contract: accepts `--source` image or directory and writes YOLO labels plus `fruit_yolo_predict_summary.json`.
- `refine_yolo_boxes_with_sam.py`
  - Reusable directly.
  - Contract: accepts image directory plus labels directory and writes SAM-refined crops, masks, overlays, and `sam_refine_report.json`.
- `extract_leaf_sign_rois.py`
  - Reusable directly.
  - Contract: accepts image directory and segmentation mask directory and writes leaf ROI crops, masks, overlays, and `leaf_roi_manifest.csv/json`.
- `compute_leaf_sign_features.py`
  - Reusable directly.
  - Contract: accepts leaf ROI manifest and writes feature CSV, JSONL, and per-ROI JSON rows.
- `extract_leaf_patch_candidates.py`
  - Reusable directly.
  - Contract: accepts leaf ROI manifest plus feature CSV and writes patch candidate CSV/JSON and overlay artifacts.
- `build_leaf_sign_manifest.py`
  - Reusable directly.
  - Contract: accepts ROI/features/patch manifests and writes a leaf-sign learning manifest.
- `train_dino_leaf_sign.py`
  - Reusable directly for leaf-side embeddings and anomaly scaffolding.
  - Contract: accepts leaf-sign manifest and writes embeddings, anomaly outputs, and summary JSON.
- `train_strawberry_dinov2_refiner.py`
  - Existing fruit-side DINO trainer is reusable as a training utility, not a per-image inference stage.
  - Current repo does not expose a dedicated per-image fruit DINO inference script.
- `reason/llava_client.py`
  - Reusable client abstraction for reasoning.
  - Current config supports `openai_chat` and `ollama_generate`; the batch wrapper can keep backend choice configurable.
- `visualize_qc_report.py`
  - Reusable directly.
  - Contract: matches by image id/name across optional manifests and writes one QC panel per image plus summary CSV/JSONL.

## Keep / extend / add-new

- Keep:
  - all stable model stage scripts above
  - existing leaf and fruit logic
  - current reasoning client contract
- Extend:
  - none of the stable model scripts are required for the orchestration layer
- Add new:
  - manifest builder
  - artifact path helper
  - per-stage batch wrappers
  - full pipeline orchestrator
  - retry / summary / export utilities

## Insertion points

- Batch manifest entrypoint:
  - `build_batch_manifest.py`
- Shared artifact path resolver:
  - `artifact_paths.py`
- Per-stage wrappers:
  - `run_batch_yolo.py`
  - `run_batch_sam_refine.py`
  - `run_batch_leaf_sign.py`
  - `run_batch_dino_refine.py`
  - `run_batch_vllm_reasoning.py`
  - `run_batch_qc.py`
- Top-level sequencing:
  - `run_full_batch_pipeline.py`
- Resume / reporting:
  - `retry_failed_stage.py`
  - `summarize_batch_status.py`
  - `export_batch_summary.py`

## Notes

- The orchestration layer isolates work per image so one failure does not terminate the full batch.
- The fruit DINO stage currently prepares per-image DINO-ready fruit manifests and runs leaf-side DINO embedding/anomaly scaffolding.
- A future fruit-side DINO inference script can be dropped into the `dino` wrapper without changing the manifest or artifact layout.
