"""Single-image processing wrapper for the operator UI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

from classify.dinov2_embed import build_dino_embedder
from reason.llava_client import LlavaClient, build_llava_client
from strawberry.vllm_schema import validate_local_leaf_triage
from strawberry.services.case_store import CasePaths, load_case_json, save_case_json, to_case_url


REPO_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"
STRAWBERRY_ROOT = REPO_ROOT / "strawberry"


def load_settings() -> Dict[str, Any]:
    if SETTINGS_PATH.exists():
        return yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8")) or {}
    return {}


def _run_command(args: List[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(args, capture_output=True, text=True)
    log_path.write_text(
        json.dumps(
            {
                "args": args,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(args)}")


def _semantic_mask_for(image_path: Path) -> Path | None:
    semantic_dir = STRAWBERRY_ROOT / "semantic_full" / "masks"
    candidate = semantic_dir / f"{image_path.stem}.png"
    if candidate.exists():
        return candidate
    return None


def _write_overlay(image_path: Path, mask_path: Path, overlay_path: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if image is None or mask is None:
        return
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask_bool = mask > 0
    overlay = image.copy()
    overlay[mask_bool] = (0.7 * overlay[mask_bool] + 0.3 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.imwrite(str(overlay_path), overlay)


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_leaf_rois(manifest_path: Path) -> List[Dict[str, Any]]:
    data = _load_json(manifest_path)
    if isinstance(data, list):
        return data
    return []


def _build_leaf_embeddings(settings: Dict[str, Any], rois: List[Dict[str, Any]], output_path: Path) -> Dict[str, Any]:
    embedder = build_dino_embedder(settings)
    rows = []
    for row in rois:
        crop_path = Path(str(row.get("tight_crop_path") or row.get("context_crop_path") or ""))
        if not crop_path.exists():
            continue
        image = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        embedding = embedder.embed(image)
        rows.append({
            "roi_id": row.get("roi_id"),
            "crop_path": str(crop_path),
            "embedding": embedding.tolist(),
        })
    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {
        "embedding_count": len(rows),
        "embeddings_path": str(output_path),
    }


def run_leaf_pipeline(paths: CasePaths, image_path: Path, settings: Dict[str, Any]) -> Dict[str, Any]:
    leaf_dir = paths.leaf_dir
    leaf_dir.mkdir(parents=True, exist_ok=True)
    roi_dir = leaf_dir / "roi"
    roi_dir.mkdir(parents=True, exist_ok=True)
    feature_dir = leaf_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = leaf_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)

    mask_source = _semantic_mask_for(image_path)
    if mask_source is None:
        return {
            "status": "no_mask",
            "message": "No semantic mask found for this image.",
        }

    mask_dir = leaf_dir / "semantic_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_path = mask_dir / mask_source.name
    shutil.copy2(mask_source, mask_path)

    overlay_path = leaf_dir / "overlay.png"
    _write_overlay(image_path, mask_path, overlay_path)

    extract_script = STRAWBERRY_ROOT / "extract_leaf_sign_rois.py"
    log_path = leaf_dir / "leaf_roi_extract.log.json"
    _run_command(
        [
            sys.executable,
            str(extract_script),
            "--image-dir",
            str(paths.source_dir),
            "--mask-dir",
            str(mask_dir),
            "--output-dir",
            str(roi_dir),
            "--save-overlays",
        ],
        log_path,
    )

    manifest_json = roi_dir / "leaf_roi_manifest.json"
    rois = _load_leaf_rois(manifest_json)

    features_script = STRAWBERRY_ROOT / "compute_leaf_sign_features.py"
    features_log = feature_dir / "leaf_features.log.json"
    _run_command(
        [
            sys.executable,
            str(features_script),
            "--leaf-roi-manifest",
            str(manifest_json),
            "--output-dir",
            str(feature_dir),
        ],
        features_log,
    )

    patch_script = STRAWBERRY_ROOT / "extract_leaf_patch_candidates.py"
    patch_log = patch_dir / "leaf_patches.log.json"
    _run_command(
        [
            sys.executable,
            str(patch_script),
            "--leaf-roi-manifest",
            str(manifest_json),
            "--leaf-features-csv",
            str(feature_dir / "leaf_sign_features.csv"),
            "--output-dir",
            str(patch_dir),
            "--save-overlays",
        ],
        patch_log,
    )

    dino_summary = _build_leaf_embeddings(settings, rois, leaf_dir / "leaf_roi_embeddings.json")

    return {
        "status": "complete",
        "mask_path": str(mask_path),
        "overlay_path": str(overlay_path),
        "roi_manifest": str(manifest_json),
        "rois": rois,
        "feature_summary": str(feature_dir / "leaf_sign_features_summary.json"),
        "patch_summary": str(patch_dir / "leaf_patch_candidates_summary.json"),
        "dino_embeddings": dino_summary,
    }



def _preferred_runtime_device() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
def _resolve_yolo_model() -> Path:
    for candidate in (STRAWBERRY_ROOT / "yolo11n.pt", STRAWBERRY_ROOT / "yolov8n.pt"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No YOLO model weights found in strawberry/")


def _load_yolo_class_map() -> Dict[str, str]:
    path = STRAWBERRY_ROOT / "fruit_yolo_class_map.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return {str(k): str(v) for k, v in data.items()}


def _parse_yolo_labels(label_path: Path, class_map: Dict[str, str]) -> List[Dict[str, Any]]:
    if not label_path.exists():
        return []
    detections = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        class_id = parts[0]
        x, y, w, h = [float(value) for value in parts[1:5]]
        conf = float(parts[5]) if len(parts) > 5 else None
        detections.append({
            "class_id": int(class_id),
            "class_name": class_map.get(class_id, class_id),
            "bbox_xywh_norm": [x, y, w, h],
            "confidence": conf,
        })
    return detections


def run_fruit_pipeline(paths: CasePaths, image_path: Path) -> Dict[str, Any]:
    fruit_dir = paths.fruit_dir
    fruit_dir.mkdir(parents=True, exist_ok=True)
    model_path = _resolve_yolo_model()

    predict_script = STRAWBERRY_ROOT / "predict_yolo_fruit.py"
    log_path = fruit_dir / "fruit_predict.log.json"
    _run_command(
        [
            sys.executable,
            str(predict_script),
            "--model",
            str(model_path),
            "--source",
            str(image_path),
            "--project",
            str(fruit_dir),
            "--name",
            "fruit_predict",
            "--save-conf",
            "--device",
            _preferred_runtime_device(),
            "--save-overlays",
            "--exist-ok",        ],
        log_path,
    )

    summary_path = fruit_dir / "fruit_predict" / "fruit_yolo_predict_summary.json"
    label_path = fruit_dir / "fruit_predict" / "labels" / f"{image_path.stem}.txt"
    detections = _parse_yolo_labels(label_path, _load_yolo_class_map())

    overlay_path = fruit_dir / "fruit_predict" / f"{image_path.stem}.jpg"
    if not overlay_path.exists():
        overlay_path = fruit_dir / "fruit_predict" / f"{image_path.stem}.png"

    return {
        "status": "complete",
        "model_path": str(model_path),
        "summary_path": str(summary_path),
        "labels_path": str(label_path),
        "detections": detections,
        "overlay_path": str(overlay_path) if overlay_path.exists() else "",
    }


def _run_local_triage(client: LlavaClient, image_path: Path, prompt: str, roi_ids: List[str]) -> Tuple[Dict[str, Any], List[str]]:
    if client.config.mock_mode:
        raise RuntimeError("Local VLM mock_mode is enabled; disable it for real prompts.")
    result = client.analyze_region(str(image_path), prompt)
    payload = result.raw_json or {}
    normalized, errors = validate_local_leaf_triage(payload, image_path.stem, roi_ids=roi_ids)
    return {
        "called": result.called,
        "visual_summary": result.visual_summary,
        "issue_categories": result.issue_categories,
        "raw_json": payload,
        "normalized": normalized,
    }, errors


def process_case(paths: CasePaths) -> Dict[str, Any]:
    settings = load_settings()
    case_json = load_case_json(paths.case_dir)
    source_image = Path(case_json.get("source", {}).get("image_path", ""))
    if not source_image.exists():
        raise FileNotFoundError("Source image missing")

    leaf_output = run_leaf_pipeline(paths, source_image, settings)
    fruit_output = run_fruit_pipeline(paths, source_image)

    case_json["leaf"] = leaf_output
    case_json["fruit"] = fruit_output
    case_json["status"] = "processed"

    roi_ids = [str(row.get("roi_id")) for row in leaf_output.get("rois", []) if row.get("roi_id")]
    local_prompt = "Summarize leaf ROI evidence and highlight anything that looks anomalous."
    llava_client = build_llava_client(settings)
    triage_payload = {}
    triage_errors: List[str] = []
    try:
        triage_payload, triage_errors = _run_local_triage(llava_client, source_image, local_prompt, roi_ids)
    except RuntimeError as exc:
        triage_payload = {"called": False, "error": str(exc)}
        triage_errors = ["local_vlm_unavailable"]

    case_json.setdefault("vllm", {})
    case_json["vllm"]["local_triage"] = triage_payload
    case_json["vllm"]["local_triage_errors"] = triage_errors

    save_case_json(paths.case_dir, case_json)
    return case_json


def build_case_response(case_json: Dict[str, Any]) -> Dict[str, Any]:
    def _url_or_empty(path_str: str) -> str:
        if not path_str:
            return ""
        return to_case_url(Path(path_str))

    response = dict(case_json)
    source = response.get("source", {})
    if isinstance(source, dict):
        source["image_url"] = _url_or_empty(source.get("image_path", ""))
        response["source"] = source

    leaf = response.get("leaf", {})
    if isinstance(leaf, dict):
        leaf["mask_url"] = _url_or_empty(leaf.get("mask_path", ""))
        leaf["overlay_url"] = _url_or_empty(leaf.get("overlay_path", ""))
        rois = []
        for row in leaf.get("rois", []) if isinstance(leaf.get("rois", []), list) else []:
            if not isinstance(row, dict):
                continue
            row = dict(row)
            for key in (
                "tight_crop_path",
                "context_crop_path",
                "overlay_path",
                "mask_path",
                "context_mask_path",
                "tight_mask_path",
            ):
                if row.get(key):
                    row[f"{key}_url"] = _url_or_empty(str(row.get(key)))
            rois.append(row)
        leaf["rois"] = rois
        response["leaf"] = leaf

    fruit = response.get("fruit", {})
    if isinstance(fruit, dict):
        fruit["overlay_url"] = _url_or_empty(fruit.get("overlay_path", ""))
        response["fruit"] = fruit

    return response



