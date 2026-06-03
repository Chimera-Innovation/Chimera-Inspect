# Cleanup Move Log (2026-03-30)

This log records the repo cleanup moves that separated generated outputs from core source.

## Runs: batch
- strawberry/batch_run_500 -> strawberry/runs/batch/batch_run_500

## Runs: smoke
- strawberry/batch_smoke_10 -> strawberry/runs/smoke/batch_smoke_10
- strawberry/batch_smoke_50 -> strawberry/runs/smoke/batch_smoke_50
- strawberry/class_balance_smoke10 -> strawberry/runs/smoke/class_balance_smoke10
- strawberry/class_balance_train_balanced_smoke -> strawberry/runs/smoke/class_balance_train_balanced_smoke
- strawberry/class_balance_train_raw_smoke -> strawberry/runs/smoke/class_balance_train_raw_smoke
- strawberry/feedback_smoke10 -> strawberry/runs/smoke/feedback_smoke10
- strawberry/leaf_sign_smoke_export -> strawberry/runs/smoke/leaf_sign_smoke_export
- strawberry/quality_signal_smoke10 -> strawberry/runs/smoke/quality_signal_smoke10
- strawberry/review_queue_smoke10 -> strawberry/runs/smoke/review_queue_smoke10
- strawberry/vllm_case_smoke10 -> strawberry/runs/smoke/vllm_case_smoke10
- strawberry/smoke_output -> strawberry/runs/smoke/smoke_output

## Runs: validation
- strawberry/class_balance_fullval_balanced -> strawberry/runs/validation/class_balance_fullval_balanced
- strawberry/class_balance_fullval_raw -> strawberry/runs/validation/class_balance_fullval_raw
- strawberry/class_balance_subset50_raw -> strawberry/runs/validation/class_balance_subset50_raw
- strawberry/qc_leaf_val_subset_dino -> strawberry/runs/validation/qc_leaf_val_subset_dino
- strawberry/qc_leaf_val_subset_export -> strawberry/runs/validation/qc_leaf_val_subset_export
- strawberry/qc_leaf_val_subset_features -> strawberry/runs/validation/qc_leaf_val_subset_features
- strawberry/qc_leaf_val_subset_inputs -> strawberry/runs/validation/qc_leaf_val_subset_inputs
- strawberry/qc_leaf_val_subset_manifest -> strawberry/runs/validation/qc_leaf_val_subset_manifest
- strawberry/qc_leaf_val_subset_patches -> strawberry/runs/validation/qc_leaf_val_subset_patches
- strawberry/shared_dino_full -> strawberry/runs/validation/shared_dino_full
- strawberry/validation_smoke10 -> strawberry/runs/validation/validation_smoke10
- strawberry/validation_subset50 -> strawberry/runs/validation/validation_subset50
- strawberry/yolo_fruit_runs -> strawberry/runs/validation/yolo_fruit_runs
- strawberry/yolo_sam_dino_val -> strawberry/runs/validation/yolo_sam_dino_val
- strawberry/yolo_sam_dino_val_moved -> strawberry/runs/validation/yolo_sam_dino_val_moved
- strawberry/yolo_sam_refined_val -> strawberry/runs/validation/yolo_sam_refined_val

## Runs: QC
- strawberry/qc_panels_smoke -> strawberry/runs/qc/qc_panels_smoke
- strawberry/qc_panels_val_full -> strawberry/runs/qc/qc_panels_val_full

## Archive: legacy outputs
- strawberry/chain_test20 -> strawberry/archive/legacy_outputs/chain_test20
- strawberry/chain_test20_clean -> strawberry/archive/legacy_outputs/chain_test20_clean
- strawberry/chain_test20_moved -> strawberry/archive/legacy_outputs/chain_test20_moved
- strawberry/artifacts -> strawberry/archive/legacy_outputs/artifacts

## Archive: scratch
- strawberry/tmp_leaf_review_check -> strawberry/archive/scratch/tmp_leaf_review_check
- strawberry/tmp_leaf_ui_check -> strawberry/archive/scratch/tmp_leaf_ui_check
- strawberry/__pycache__ -> strawberry/archive/scratch/__pycache__

## Docs
- strawberry/FRUIT_YOLO_BASELINE_REPORT.md -> strawberry/docs/FRUIT_YOLO_BASELINE_REPORT.md
- strawberry/LEAF_SIGN_DINO_BASELINE_REPORT.md -> strawberry/docs/LEAF_SIGN_DINO_BASELINE_REPORT.md
- strawberry/PHASE0_strawberry_baseline_report.md -> strawberry/docs/PHASE0_strawberry_baseline_report.md
- strawberry/leaf_sign_baseline_report.md -> strawberry/docs/leaf_sign_baseline_report.md
- strawberry/batch_orchestration_baseline_report.md -> strawberry/docs/batch_orchestration_baseline_report.md
- strawberry/quality_reasoning_review_gap_report.md -> strawberry/docs/quality_reasoning_review_gap_report.md
- strawberry/strawberry_architecture_notes.md -> strawberry/docs/strawberry_architecture_notes.md
