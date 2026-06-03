# REPO_MAP

This repo contains the Chimera-Inspect pipeline for strawberry leaf/fruit processing. The layout separates core source from generated outputs.

## Top-level
- api/: FastAPI service entrypoints.
- classify/, intake/, reason/, segment/, similarity/, storage/: core pipeline modules.
- config/: active runtime settings (e.g. settings.yaml).
- strawberry/: strawberry-specific pipeline code, docs, datasets, and run outputs.
- launch_leaf_triage.bat: Windows launcher for the leaf triage bundle.

## strawberry/
### Core source (keep versioned)
- *.py scripts in strawberry/: batch orchestration, extractors, training, review, and validation harnesses.
- leaf_roi_contract.py, vllm_schema.py: contracts/schemas.
- fruit_yolo_class_map.json, smoke_bedrow_corrections.json: reusable configs.
- semantic_full/: semantic masks dataset used by leaf pipeline.
- yolo_fruit_full_dataset/: dataset assets (labels, dataset.yaml).
- yolo11n.pt, yolov8n.pt: model weights used by YOLO workflows (leave versioned only if intentional).

### Docs (keep versioned)
- strawberry/docs/: baseline reports, architecture notes, gap reports, and other long-lived documentation.

### Generated outputs (do not commit)
- strawberry/runs/: generated outputs from batch/smoke/validation/qc runs.
- strawberry/archive/: older or scratch outputs preserved but excluded from core source.

## Where new run outputs should go
- Use strawberry/runs/batch for full runs.
- Use strawberry/runs/smoke for smoke tests.
- Use strawberry/runs/validation for validation exports.
- Use strawberry/runs/qc for QC panel outputs.
- Use strawberry/runs/review_ui for generated UI bundles.

## What should never be committed
- Any folder under strawberry/runs/ or strawberry/archive/.
- Generated artifacts, previews, reports, review queues, UI bundles, or temporary scratch.
- Large generated outputs from QC or validation runs.

## What should stay versioned
- Core Python modules and scripts.
- Contracts/schemas and reusable configs.
- Long-lived documentation in strawberry/docs/.
- Dataset manifests or canonical datasets that the pipeline depends on.
