# Quality, Reasoning, Review, and Feedback Baseline

## Inspected files

- `run_full_batch_pipeline.py`
- `visualize_qc_report.py`
- `run_batch_leaf_sign.py`
- `compute_leaf_sign_features.py`
- `extract_leaf_patch_candidates.py`
- `train_strawberry_dinov2_refiner.py`
- `train_strawberry_roi_classifier.py`
- `run_batch_vllm_reasoning.py`
- `reason/llava_client.py`
- `reason/prompts.py`
- `config/settings.yaml`
- `batch_utils.py`
- `artifact_paths.py`
- `summarize_batch_status.py`
- `export_batch_summary.py`
- sample artifact outputs from `batch_smoke_10`, `batch_smoke_50`, and `yolo_sam_dino_val_moved`

## What already exists

### Leaf quality

- Leaf ROIs, feature extraction, patch candidates, leaf-sign manifest building, DINO leaf embeddings/anomaly, and preview tooling already exist.
- Existing outputs include mask-aware morphology/color/texture features and patch candidate artifacts.
- Current gap: no dedicated quality summary or flagging tool that measures ROI validity, feature completeness, patch coverage, and suspicious cases across a batch.

### Minority class robustness

- The fruit trainer already emits confusion matrices plus per-class precision and recall.
- Existing gap: no balancing manifest builder, no class-balance summary, no macro F1 reporting layer, and no explicit weak-class reporting flow for `unripe_fruit`, `small_green`, and `large_green`.

### vLLM reasoning

- Existing reasoning path is `reason/llava_client.py` with `openai_chat` and `ollama_generate` request formats.
- Current batch wrapper `run_batch_vllm_reasoning.py` builds a lightweight prompt from artifact summaries.
- Existing gap: no dedicated case-payload builder, no structured case-response schema, no dry-run payload export, and no schema validation / malformed-response capture.

### Review export

- QC panels already exist and batch exports include QC image paths.
- Existing gap: no explicit review queue that prioritizes anomalies, weak-class fruit findings, vLLM high-risk cases, low-confidence crops, or QC flags.

### Feedback ingestion

- No dedicated annotation feedback log, ingestion path, or training-feedback conversion currently exists.
- Existing gap: no machine-readable feedback queue and no converter into future DINO / leaf-sign training items.

### Validation

- Existing repo already has smoke-style batch outputs and direct stage CLIs.
- Existing gap: no dedicated validation harness for leaf quality, class balance, reasoning payloads, review export, and feedback ingestion.

## Keep / extend / add-new

- Keep:
  - existing batch manifest and artifact store
  - stable fruit, leaf, and QC stage scripts
  - existing LLaVA/OpenAI-compatible client wrapper
- Extend:
  - reporting around leaf outputs
  - class-balance reporting around fruit manifests and training metrics
  - reasoning via a schema-bound case payload layer
- Add new:
  - `summarize_leaf_signal_quality.py`
  - `preview_leaf_signal_quality.py`
  - `build_balanced_dino_manifest.py`
  - `summarize_class_balance.py`
  - `vllm_schema.py`
  - `build_vllm_case_payload.py`
  - `run_vllm_case_summary.py`
  - `export_review_queue.py`
  - `summarize_review_queue.py`
  - `annotation_feedback_log.py`
  - `ingest_review_feedback.py`
  - `summarize_training_feedback.py`
  - `validate_quality_reasoning_review_loop.py`

## Insertion points

- Leaf quality tools should read from per-image artifact roots under `artifacts/<image_id>/leaf` and `artifacts/<image_id>/dino/leaf_sign`.
- Class-balance tools should aggregate fruit DINO manifests from `artifacts/<image_id>/dino/fruit_manifest` or operate on an exported combined manifest.
- Structured reasoning should build case payloads directly from existing artifact summaries and QC flags, then write results back under `artifacts/<image_id>/vllm`.
- Review queue export should consume manifest rows plus leaf quality, vLLM, fruit manifest, and QC panel references.
- Feedback ingestion should remain append-only and write derived training items under a separate feedback output root.
- The validation harness should orchestrate the new summary/export scripts over existing batch artifact roots without changing the core pipeline.
