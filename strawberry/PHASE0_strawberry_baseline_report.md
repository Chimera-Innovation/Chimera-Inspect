# PHASE 0 — Strawberry Baseline Report

## Completed
- Inspected the current Chimera inference baselines:
  - `D:\Chimera_Airsim\PythonClient\multirotor\Chimera_Phase1\Chimera_Phase1.py`
  - `D:\Chimera_Airsim\PythonClient\multirotor\Chimera_Phase1\Chimera_Phase1_v4.py`
- Inspected the current Chimera trainer baselines:
  - `D:\Chimera_Airsim\PythonClient\multirotor\Chimera_Phase1\train_seghead_local.py`
  - `D:\Chimera_Airsim\PythonClient\multirotor\Chimera_Phase1\train_seghead_local_v2.py`
- Verified the strawberry dataset root:
  - `D:\strawberry_annotated\strawberry`
- Ran safe checks only:
  - Python syntax compile smoke test on the baseline scripts
  - import checks for the existing segmentation stack
  - COCO path validation

## Dataset Structure Summary

### Primary Dataset Root
- `D:\strawberry_annotated\strawberry`

### JSON Inventory
- `D:\strawberry_annotated\strawberry\coco.json`

This is the only JSON file present under the dataset root, so it is the primary annotations file.

### Image Layout
- Flat layout
- Image directory:
  - `D:\strawberry_annotated\strawberry`
- Referenced images in `coco.json`: `500`
- Missing image references from `coco.json`: `0`

### Split Layout
- No `train/val/test` subdirectories detected under the dataset root
- No split-specific JSON files detected under the dataset root
- Current dataset should be treated as one flat annotated pool unless we create splits explicitly

### COCO Mask Encoding
- Annotation count: `3466`
- Categories: `10`
- Segmentation encoding detected:
  - `3466` compressed RLE masks
  - no polygon entries detected in this dataset root
- `iscrowd` distribution:
  - `iscrowd=1` for all `3466` annotations

### Category Counts
- `1 Bud`: `6`
- `2 Calyx`: `497`
- `3 Detached Fruit`: `80`
- `4 Flower`: `490`
- `5 Large green`: `378`
- `6 Leaf`: `500`
- `7 Ripe fruit`: `171`
- `8 Small Green`: `393`
- `9 Stem`: `500`
- `10 Unripe fruit`: `451`

## Existing Script Summary

### `train_seghead_local.py`
- Decision: `keep for reference`
- Notes:
  - earliest lightweight local trainer
  - frozen MobileSAM encoder + `SimpleSegHead`
  - expects RGB semantic masks interpreted through `labelmap.txt`
  - no IoU reporting
  - no best checkpoint saving
  - no early stopping

### `train_seghead_local_v2.py`
- Decision: `extend conceptually, do not overwrite`
- Notes:
  - strongest current trainer baseline
  - despite the filename, this contains the combo-loss / TensorBoard trainer behavior
  - frozen MobileSAM encoder + `SimpleSegHead`
  - combo loss (CE + Dice)
  - per-class IoU and mean IoU
  - best-checkpoint saving and early stopping
  - still tied to RGB labelmap masks, not COCO JSON

### `train_seghead_local_best_combo_tb.py`
- No separate file with this exact name was found in the current `Chimera_Phase1` folder.
- The code expected from that trainer appears to live inside `train_seghead_local_v2.py`.

### `Chimera_Phase1.py`
- Decision: `keep for reference`
- Notes:
  - original AirSim mission/inference baseline
  - uses `seg_head.pth`
  - older NDVI + wheat workflow

### `Chimera_Phase1_v4.py`
- Decision: `keep as current inference baseline`
- Notes:
  - strongest current inference/mission baseline
  - uses `seg_head_best.pth`
  - still wheat/NDVI oriented and not suitable as-is for strawberry plant-part segmentation

## Current Format Assumptions
- Existing training code expects:
  - RGB semantic masks interpreted through `labelmap.txt`
- Existing training code does not expect:
  - COCO JSON directly
- Existing code already supports:
  - per-class IoU and mean IoU in the stronger trainer
  - best checkpoint saving in the stronger trainer

## Safe Tests Run
- `PY_COMPILE_OK Chimera_Phase1.py`
- `PY_COMPILE_OK Chimera_Phase1_v4.py`
- `PY_COMPILE_OK train_seghead_local.py`
- `PY_COMPILE_OK train_seghead_local_v2.py`
- successful imports in WSL for:
  - `torch`
  - `PIL`
  - `cv2`
  - `numpy`
  - `huggingface_hub`
  - `mobile_sam`
  - `segment_anything`
  - `pycocotools`
  - `pycocotools.mask`
- existing checkpoints present in the POC tree:
  - `seg_head.pth`
  - `seg_head_best.pth`
  - `seg_head_best_v2.pth`

## Baseline Decision
- Best current trainer baseline:
  - `train_seghead_local_v2.py`
- Best current inference baseline:
  - `Chimera_Phase1_v4.py`
- Best path forward:
  - add a new COCO-native strawberry pipeline in `D:\Chimera_Inspect\strawberry`
  - preserve the existing Chimera Inspect anomaly engine
  - keep the new segmentation head baseline minimal:
    - frozen MobileSAM embeddings
    - adaptive linear segmentation head
