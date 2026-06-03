"""Runtime helpers for real batch review items backed by the single-image pipeline."""

from __future__ import annotations

import ast
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

from reason.llava_client import build_llava_client
from strawberry.vllm_schema import validate_local_leaf_triage
from strawberry.services.case_store import CasePaths, load_case_json, save_case_json
from strawberry.services.process_single_image import (
    _load_yolo_class_map,
    _parse_yolo_labels,
    _preferred_runtime_device,
    _resolve_yolo_model,
    _run_command,
    load_settings,
    run_leaf_pipeline,
)
from strawberry.services.rgb_inspection import run_rgb_inspection
from strawberry.services.run_chatgpt_prompt import run_chatgpt_prompt
from strawberry.services.run_local_prompt import run_local_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
REVIEW_ROOT = REPO_ROOT / "review_batches"
STRAWBERRY_ROOT = REPO_ROOT / "strawberry"
DEFAULT_LOCAL_PROMPT = "Summarize visible RGB strawberry field issues and prioritize where the farmer should inspect first."
RIPENESS_CLASSES = {"ripe_fruit", "unripe_fruit", "small_green", "large_green"}


def _utc_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


def review_batch_url(path_str: str | Path) -> str:
    if not path_str:
        return ""
    path = Path(path_str)
    try:
        relative = path.resolve().relative_to(REVIEW_ROOT.resolve())
    except Exception:
        return ""
    return f"/review_batches/{relative.as_posix()}"


def build_review_case_paths(batch_id: str, item_id: str) -> CasePaths:
    case_dir = REVIEW_ROOT / batch_id / "cases" / item_id
    return CasePaths(
        case_id=item_id,
        case_dir=case_dir,
        source_dir=case_dir / "source",
        leaf_dir=case_dir / "leaf",
        fruit_dir=case_dir / "fruit",
        vllm_dir=case_dir / "vllm",
        qc_dir=case_dir / "qc",
        review_dir=case_dir / "review",
    )


def initialize_review_case(batch_id: str, item: Dict[str, Any]) -> CasePaths:
    source_path = Path(str(item.get("source_image_path", "")))
    if not source_path.exists():
        raise FileNotFoundError(f"Missing source image for review item: {source_path}")

    paths = build_review_case_paths(batch_id, str(item["id"]))
    for path in (
        paths.case_dir,
        paths.source_dir,
        paths.leaf_dir,
        paths.fruit_dir,
        paths.vllm_dir,
        paths.qc_dir,
        paths.review_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)

    extension = source_path.suffix or ".jpg"
    target = paths.source_dir / (Path(str(item.get("filename", source_path.name))).name or ("source" + extension))
    if not target.exists():
        shutil.copy2(source_path, target)

    case_json = {
        "case_id": paths.case_id,
        "batch_id": batch_id,
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "status": "uploaded",
        "source": {
            "filename": item.get("filename", source_path.name),
            "image_path": str(target),
            "original_upload_path": str(source_path),
        },
        "leaf": {},
        "fruit": {},
        "vllm": {},
        "review": {
            "decision": item.get("human_decision", "pending") or "pending",
            "notes": item.get("human_notes", "") or "",
            "updated_at": item.get("updated_at", ""),
        },
    }

    case_path = paths.case_dir / "case.json"
    if case_path.exists():
        existing = load_case_json(paths.case_dir)
        existing.setdefault("source", {})["image_path"] = str(target)
        existing["source"]["filename"] = item.get("filename", source_path.name)
        save_case_json(paths.case_dir, existing)
    else:
        save_case_json(paths.case_dir, case_json)

    return paths


def _read_image_shape(image_path: Path) -> Tuple[int, int]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return 1280, 720
    height, width = image.shape[:2]
    return int(width), int(height)


def _run_fruit_pipeline_with_sam(paths: CasePaths, image_path: Path) -> Dict[str, Any]:
    fruit_dir = paths.fruit_dir
    fruit_dir.mkdir(parents=True, exist_ok=True)
    model_path = _resolve_yolo_model()

    predict_script = STRAWBERRY_ROOT / "predict_yolo_fruit.py"
    log_path = fruit_dir / "fruit_predict.log.json"
    _run_command(
        [
            str(Path(__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe") if (Path(__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe").exists() else __import__("sys").executable,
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

    sam_status = "skipped"
    sam_message = "SAM refinement not attempted."
    sam_manifest = fruit_dir / "sam_refine" / "sam_refined_manifest.json"
    sam_report = fruit_dir / "sam_refine" / "sam_refine_report.json"
    sam_rows: List[Dict[str, Any]] = []

    if label_path.exists() and label_path.read_text(encoding="utf-8").strip():
        sam_script = STRAWBERRY_ROOT / "refine_yolo_boxes_with_sam.py"
        checkpoint_candidate = STRAWBERRY_ROOT / "mobile_sam.pt"
        if sam_script.exists() and checkpoint_candidate.exists():
            sam_input_images = fruit_dir / "sam_inputs" / "images"
            sam_input_labels = fruit_dir / "sam_inputs" / "labels"
            sam_input_images.mkdir(parents=True, exist_ok=True)
            sam_input_labels.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, sam_input_images / image_path.name)
            shutil.copy2(label_path, sam_input_labels / label_path.name)
            sam_log_path = fruit_dir / "sam_refine.log.json"
            _run_command(
                [
                    str(Path(__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe") if (Path(__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe").exists() else __import__("sys").executable,
                    str(sam_script),
                    "--image-dir",
                    str(sam_input_images),
                    "--labels-dir",
                    str(sam_input_labels),
                    "--output-dir",
                    str(fruit_dir / "sam_refine"),
                    "--checkpoint-path",
                    str(checkpoint_candidate),
                    "--save-overlays",
                ],
                sam_log_path,
            )
            if sam_manifest.exists():
                sam_rows = json.loads(sam_manifest.read_text(encoding="utf-8"))
            sam_status = "complete"
            sam_message = "YOLO boxes refined with MobileSAM."
        else:
            sam_status = "unavailable"
            sam_message = "MobileSAM checkpoint not found at strawberry/mobile_sam.pt."

    return {
        "status": "complete",
        "model_path": str(model_path),
        "summary_path": str(summary_path),
        "labels_path": str(label_path),
        "detections": detections,
        "overlay_path": str(overlay_path) if overlay_path.exists() else "",
        "sam_status": sam_status,
        "sam_message": sam_message,
        "sam_manifest_path": str(sam_manifest) if sam_manifest.exists() else "",
        "sam_report_path": str(sam_report) if sam_report.exists() else "",
        "sam_rows": sam_rows,
    }


def _run_initial_local_triage(case_json: Dict[str, Any], settings: Dict[str, Any], source_image: Path) -> Tuple[Dict[str, Any], List[str]]:
    roi_ids = [str(row.get("roi_id")) for row in case_json.get("leaf", {}).get("rois", []) if row.get("roi_id")]
    client = build_llava_client(settings)
    if client.config.mock_mode:
        raise RuntimeError("Local VLM mock_mode is enabled; disable it for real prompts.")
    rgb = case_json.get("rgb", {}) if isinstance(case_json.get("rgb"), dict) else {}
    if rgb:
        prompt = (
            "Return ONLY JSON for RGB strawberry field triage with keys: summary, overall_risk, "
            "triage_confidence, inspection_reasons, recommended_first_action. Do not diagnose disease. "
            "Focus on visible bed, crown, gap, weak plant, brown/dead crown, weed, and concern-zone evidence.\n\n"
            f"Computed RGB evidence summary:\n{rgb.get('farmer_summary', '')}"
        )
        result = client.analyze_region(str(source_image), prompt)
        payload = result.raw_json or {}
        record = {
            "prompt": prompt,
            "called": result.called,
            "visual_summary": result.visual_summary or payload.get("summary"),
            "issue_categories": result.issue_categories,
            "raw_json": payload,
            "normalized": {
                "summary": payload.get("summary") or result.visual_summary or "",
                "overall_risk": payload.get("overall_risk", ""),
                "triage_confidence": payload.get("triage_confidence", 0.0),
                "recommended_first_action": payload.get("recommended_first_action", ""),
                "inspection_reasons": payload.get("inspection_reasons", []),
            },
            "errors": [],
            "created_at": _utc_now(),
        }
        return record, []

    result = client.analyze_region(str(source_image), DEFAULT_LOCAL_PROMPT)
    payload = result.raw_json or {}
    normalized, errors = validate_local_leaf_triage(payload, source_image.stem, roi_ids=roi_ids)
    record = {
        "prompt": DEFAULT_LOCAL_PROMPT,
        "called": result.called,
        "visual_summary": result.visual_summary,
        "issue_categories": result.issue_categories,
        "raw_json": payload,
        "normalized": normalized,
        "errors": errors,
        "created_at": _utc_now(),
    }
    return record, errors


def process_review_item(batch_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
    settings = load_settings()
    paths = initialize_review_case(batch_id, item)
    case_json = load_case_json(paths.case_dir)
    source_image = Path(case_json.get("source", {}).get("image_path", ""))
    if not source_image.exists():
        raise FileNotFoundError(f"Missing copied source image for review item: {source_image}")

    rgb_output = run_rgb_inspection(paths, source_image)

    case_json["rgb"] = rgb_output
    case_json["leaf"] = case_json.get("leaf", {"status": "skipped", "message": "RGB-only MVP path; leaf pipeline not run for batch review."})
    case_json["fruit"] = case_json.get("fruit", {"status": "skipped", "message": "RGB-only MVP path; fruit YOLO/SAM not run for batch review."})
    case_json["status"] = "processed"

    try:
        triage_payload, triage_errors = _run_initial_local_triage(case_json, settings, source_image)
    except RuntimeError as exc:
        triage_payload = {"called": False, "error": str(exc), "created_at": _utc_now()}
        triage_errors = ["local_vlm_unavailable"]

    case_json.setdefault("vllm", {})
    case_json["vllm"]["local_triage"] = triage_payload
    case_json["vllm"]["local_triage_errors"] = triage_errors
    save_case_json(paths.case_dir, case_json)
    return case_json


def ensure_review_item_case(batch_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
    if item.get("source_type") == "demo":
        return item
    paths = build_review_case_paths(batch_id, str(item["id"]))
    case_path = paths.case_dir / "case.json"
    if not case_path.exists() or item.get("processing_state") in {"pending", "failed"}:
        return process_review_item(batch_id, item)
    return load_case_json(paths.case_dir)


def _parse_bbox_xyxy(raw: Any) -> List[float]:
    if isinstance(raw, list):
        return [float(value) for value in raw[:4]]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, (list, tuple)):
                return [float(value) for value in list(parsed)[:4]]
        except Exception:
            return []
    return []


def _rect_points(left: float, top: float, right: float, bottom: float) -> List[List[float]]:
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _rect_from_norm(det: Dict[str, Any], width: int, height: int) -> List[float]:
    x, y, w, h = det.get("bbox_xywh_norm", [0, 0, 0, 0])
    box_w = float(w) * width
    box_h = float(h) * height
    cx = float(x) * width
    cy = float(y) * height
    left = max(0.0, cx - box_w / 2.0)
    top = max(0.0, cy - box_h / 2.0)
    right = min(float(width), cx + box_w / 2.0)
    bottom = min(float(height), cy + box_h / 2.0)
    return [left, top, right, bottom]


def _summarize_morphology(row: Dict[str, Any]) -> str:
    payload = row.get("morphology_features_json")
    if not payload:
        return ""
    try:
        data = json.loads(payload)
    except Exception:
        return ""
    area = int(round(float(data.get("area", 0)))) if data.get("area") is not None else 0
    solidity = float(data.get("solidity", 0.0) or 0.0)
    circularity = float(data.get("circularity", 0.0) or 0.0)
    return f"area={area}, solidity={solidity:.2f}, circularity={circularity:.2f}"


def _build_leaf_evidence(case_json: Dict[str, Any], image_width: int, image_height: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    leaf = case_json.get("leaf", {}) if isinstance(case_json.get("leaf"), dict) else {}
    triage = case_json.get("vllm", {}).get("local_triage", {}) if isinstance(case_json.get("vllm"), dict) else {}
    normalized = triage.get("normalized") or triage.get("response") or {}
    assessments = {row.get("roi_id"): row for row in normalized.get("roi_assessments", []) if isinstance(row, dict)}
    rois = []
    polygons = []
    total_area = 0.0

    for row in leaf.get("rois", []) if isinstance(leaf.get("rois", []), list) else []:
        bbox = _parse_bbox_xyxy(row.get("bbox_xyxy"))
        if not bbox and all(key in row for key in ("bbox_left", "bbox_top", "bbox_right", "bbox_bottom")):
            bbox = [float(row.get("bbox_left", 0)), float(row.get("bbox_top", 0)), float(row.get("bbox_right", 0)), float(row.get("bbox_bottom", 0))]
        if len(bbox) == 4:
            polygons.append({
                "id": f"leaf_{row.get('roi_id')}",
                "label": row.get("roi_id", "Leaf ROI"),
                "roi_kind": "leaf",
                "points": _rect_points(*bbox),
                "stroke": "#60a5fa",
                "fill": "rgba(96,165,250,0.18)",
                "source": "ai",
            })
            total_area += max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        assessment = assessments.get(row.get("roi_id"), {})
        rois.append({
            "roi_id": row.get("roi_id", ""),
            "bbox_xyxy": bbox,
            "tight_crop_url": review_batch_url(row.get("tight_crop_path", "")),
            "context_crop_url": review_batch_url(row.get("context_crop_path", "")),
            "mask_url": review_batch_url(row.get("mask_path", "")),
            "possible_issue": assessment.get("possible_issue", ""),
            "evidence_summary": assessment.get("evidence_summary", ""),
            "review_recommended": bool(assessment.get("review_recommended", False)),
            "status": assessment.get("status", ""),
            "confidence": float(assessment.get("confidence", 0.0) or 0.0),
            "morphology_summary": _summarize_morphology(row),
        })

    image_area = float(max(1, image_width * image_height))
    affected_area_percent = round(min(100.0, (total_area / image_area) * 100.0), 1)
    evidence = {
        "status": leaf.get("status", "pending"),
        "overlay_url": review_batch_url(leaf.get("overlay_path", "")),
        "mask_url": review_batch_url(leaf.get("mask_path", "")),
        "roi_count": len(rois),
        "dino_embedding_count": int(leaf.get("dino_embeddings", {}).get("embedding_count", 0) or 0),
        "feature_summary_url": review_batch_url(leaf.get("feature_summary", "")),
        "patch_summary_url": review_batch_url(leaf.get("patch_summary", "")),
        "triage_summary": normalized.get("summary") or triage.get("visual_summary") or leaf.get("message", ""),
        "triage_risk": normalized.get("overall_risk", ""),
        "rois": rois,
    }
    return evidence, polygons, normalized, {
        "affected_area_percent": affected_area_percent,
        "flagged_count": sum(1 for row in rois if row.get("review_recommended")),
    }


def _build_fruit_evidence(case_json: Dict[str, Any], image_width: int, image_height: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    fruit = case_json.get("fruit", {}) if isinstance(case_json.get("fruit"), dict) else {}
    detections = fruit.get("detections", []) if isinstance(fruit.get("detections"), list) else []
    sam_rows = fruit.get("sam_rows", []) if isinstance(fruit.get("sam_rows"), list) else []
    class_counts = Counter(str(row.get("class_name", "unknown")) for row in detections)
    polygons: List[Dict[str, Any]] = []
    evidence_rows: List[Dict[str, Any]] = []

    if sam_rows:
        for index, row in enumerate(sam_rows, start=1):
            class_name = str(row.get("class_name", "unknown"))
            bbox = [
                float(row.get("refined_left", row.get("yolo_left", 0)) or 0),
                float(row.get("refined_top", row.get("yolo_top", 0)) or 0),
                float(row.get("refined_right", row.get("yolo_right", 0)) or 0),
                float(row.get("refined_bottom", row.get("yolo_bottom", 0)) or 0),
            ]
            base = {
                "instance_id": row.get("instance_id", f"sam_{index}"),
                "class_name": class_name,
                "class_id": int(row.get("class_id", 0) or 0),
                "confidence": float(row.get("sam_score", 0.0) or 0.0),
                "bbox_xyxy": bbox,
                "crop_url": review_batch_url(row.get("tight_image_path", "")),
                "mask_url": review_batch_url(row.get("mask_path", "")),
                "source": "sam",
            }
            evidence_rows.append(base)
            target_kind = "flower" if class_name == "flower" else "fruit"
            polygons.append({
                "id": f"{target_kind}_{base['instance_id']}",
                "label": f"{class_name} (SAM)",
                "roi_kind": target_kind,
                "points": _rect_points(*bbox),
                "stroke": "#34d399" if target_kind == "flower" else "#f59e0b",
                "fill": "rgba(52,211,153,0.16)" if target_kind == "flower" else "rgba(245,158,11,0.16)",
                "source": "ai",
            })
            if class_name in RIPENESS_CLASSES:
                polygons.append({
                    "id": f"ripeness_{base['instance_id']}",
                    "label": class_name,
                    "roi_kind": "ripeness",
                    "points": _rect_points(*bbox),
                    "stroke": "#f97316",
                    "fill": "rgba(249,115,22,0.16)",
                    "source": "ai",
                })
    else:
        for index, row in enumerate(detections, start=1):
            class_name = str(row.get("class_name", "unknown"))
            bbox = _rect_from_norm(row, image_width, image_height)
            base = {
                "instance_id": f"yolo_{index}",
                "class_name": class_name,
                "class_id": int(row.get("class_id", 0) or 0),
                "confidence": float(row.get("confidence", 0.0) or 0.0) if row.get("confidence") is not None else 0.0,
                "bbox_xyxy": bbox,
                "crop_url": "",
                "mask_url": "",
                "source": "yolo",
            }
            evidence_rows.append(base)
            target_kind = "flower" if class_name == "flower" else "fruit"
            polygons.append({
                "id": f"{target_kind}_{base['instance_id']}",
                "label": class_name,
                "roi_kind": target_kind,
                "points": _rect_points(*bbox),
                "stroke": "#34d399" if target_kind == "flower" else "#f59e0b",
                "fill": "rgba(52,211,153,0.16)" if target_kind == "flower" else "rgba(245,158,11,0.16)",
                "source": "ai",
            })
            if class_name in RIPENESS_CLASSES:
                polygons.append({
                    "id": f"ripeness_{base['instance_id']}",
                    "label": class_name,
                    "roi_kind": "ripeness",
                    "points": _rect_points(*bbox),
                    "stroke": "#f97316",
                    "fill": "rgba(249,115,22,0.16)",
                    "source": "ai",
                })

    evidence = {
        "status": fruit.get("status", "pending"),
        "overlay_url": review_batch_url(fruit.get("overlay_path", "")),
        "detection_count": len(evidence_rows),
        "class_counts": dict(class_counts),
        "sam_status": fruit.get("sam_status", "skipped"),
        "sam_message": fruit.get("sam_message", ""),
        "sam_refined_count": len(sam_rows),
        "detections": evidence_rows,
    }
    return evidence, polygons


def _poly_from_bbox(row: Dict[str, Any]) -> List[List[float]]:
    bbox = row.get("bbox_xyxy", [])
    if not isinstance(bbox, list) or len(bbox) < 4:
        return []
    return _rect_points(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _build_rgb_evidence(case_json: Dict[str, Any], image_width: int, image_height: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    rgb = case_json.get("rgb", {}) if isinstance(case_json.get("rgb"), dict) else {}
    counts = rgb.get("counts", {}) if isinstance(rgb.get("counts"), dict) else {}
    polygons: List[Dict[str, Any]] = []

    for bed in rgb.get("beds", []) if isinstance(rgb.get("beds"), list) else []:
        polygons.append({
            "id": str(bed.get("bed_id", f"bed_{len(polygons) + 1}")),
            "label": f"{bed.get('bed_id', 'Bed')} strawberry planted bed",
            "roi_kind": "bed",
            "points": bed.get("polygon") or _poly_from_bbox(bed),
            "stroke": "#38bdf8",
            "fill": "rgba(56,189,248,0.08)",
            "source": "ai",
            "ai_confidence": float(bed.get("ai_confidence", 0.0) or 0.0),
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": bed.get("why_detected", "Aligned strawberry crown/canopy clusters with planting-line continuity."),
            "triggering_features": [
                "repeated strawberry crowns/plants",
                "green canopy clusters",
                "planting line continuity",
                "plant occupancy on mulch",
            ],
            "exportable": True,
            "bed_id": str(bed.get("bed_id", "")),
        })

    for row in rgb.get("rows", []) if isinstance(rgb.get("rows"), list) else []:
        polygons.append({
            "id": str(row.get("row_id", f"row_{len(polygons) + 1}")),
            "label": f"{row.get('row_id', 'Row')} centerline",
            "roi_kind": "row",
            "points": row.get("centerline_polygon") or row.get("centerline_points") or [],
            "stroke": "#eab308",
            "fill": "rgba(234,179,8,0.08)",
            "source": "ai",
            "ai_confidence": float(row.get("row_confidence", row.get("row_consistency_score", 0.0)) or 0.0),
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": row.get("summary", "Aligned crown/canopy sequence inferred a planted strawberry row axis."),
            "triggering_features": [
                "aligned crown pattern",
                "row centerline continuity",
                "expected crown spacing",
                f"occupancy density {row.get('occupancy_density', 0.0)}",
                f"row confidence {row.get('row_confidence', row.get('row_consistency_score', 0.0))}",
                f"alignment score {row.get('row_alignment_score', 0.0)}",
                f"spacing confidence {row.get('row_spacing_confidence', 0.0)}",
                f"continuity score {row.get('row_continuity_score', 0.0)}",
            ],
            "exportable": True,
            "bed_id": str(row.get("bed_id", "")),
            "row_id": str(row.get("row_id", "")),
        })

    for plant in rgb.get("plants", []) if isinstance(rgb.get("plants"), list) else []:
        is_weak = bool(plant.get("weak_flag"))
        is_brown = bool(plant.get("brown_dead_flag"))
        roi_kind = "dead" if is_brown else "weak" if is_weak else "plant"
        stroke = "#f97316" if is_brown else "#facc15" if is_weak else "#22c55e"
        fill = "rgba(249,115,22,0.20)" if is_brown else "rgba(250,204,21,0.16)" if is_weak else "rgba(34,197,94,0.12)"
        polygons.append({
            "id": str(plant.get("plant_id", f"plant_{len(polygons) + 1}")),
            "label": f"{plant.get('bed_id', 'bed')} crown",
            "roi_kind": roi_kind,
            "points": _poly_from_bbox(plant),
            "stroke": stroke,
            "fill": fill,
            "source": "ai",
            "ai_confidence": (
                float(plant.get("brown_dead_confidence", 0.0) or 0.0)
                if is_brown
                else float(plant.get("weakness_confidence", 0.0) or 0.0)
                if is_weak
                else float(plant.get("crown_confidence", 0.0) or 0.0)
            ),
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": (
                plant.get("brown_dead_reason", "Row-constrained crown state analysis found declining brown/dead crown behavior.")
                if is_brown
                else plant.get("weak_reason", "Crown appears significantly weaker than neighboring crowns in the same planting structure.")
                if is_weak
                else "Visible strawberry crown/canopy cluster on a planted row."
            ),
            "triggering_features": [
                f"canopy area {plant.get('canopy_area_pixels', 0.0)} px",
                f"canopy density {plant.get('canopy_density', 0.0)}",
                f"occupancy footprint {plant.get('occupancy_footprint', 0.0)}",
                f"canopy compactness {plant.get('canopy_compactness', 0.0)}",
                f"canopy fragmentation {plant.get('canopy_fragmentation', 0.0)}",
                f"texture density {plant.get('texture_density', 0.0)}",
                f"rgb vegetation confidence {plant.get('rgb_vegetation_confidence', 0.0)}",
                f"local vigor baseline {plant.get('local_vigor_baseline', 0.0)}",
                f"neighbor health baseline {plant.get('neighbor_health_baseline', 0.0)}",
                f"weakness confidence {plant.get('weakness_confidence', 0.0)}",
                f"brown/dead confidence {plant.get('brown_dead_confidence', 0.0)}",
                f"local row average deviation {plant.get('local_row_average_deviation', 0.0)}",
                f"row-relative area ratio {plant.get('row_relative_area_ratio', 0.0)}",
                f"spacing consistency {plant.get('spacing_consistency', 0.0)}",
            ],
            "exportable": True,
            "bed_id": str(plant.get("bed_id", "")),
            "row_id": str(plant.get("row_id", "")),
        })

    for slot in rgb.get("expected_positions", []) if isinstance(rgb.get("expected_positions"), list) else []:
        status = str(slot.get("status", "missing"))
        if status == "occupied":
            stroke = "#60a5fa"
            fill = "rgba(96,165,250,0.08)"
        elif status == "weak":
            stroke = "#f59e0b"
            fill = "rgba(245,158,11,0.14)"
        else:
            stroke = "#ef4444"
            fill = "rgba(239,68,68,0.14)"
        polygons.append({
            "id": str(slot.get("slot_id", f"slot_{len(polygons) + 1}")),
            "label": f"Expected crown slot: {status}",
            "roi_kind": "expected",
            "points": _poly_from_bbox(slot),
            "stroke": stroke,
            "fill": fill,
            "source": "ai",
            "ai_confidence": float(slot.get("gap_confidence", slot.get("confidence", 0.0)) or 0.0) if status == "missing" else float(slot.get("confidence", 0.0) or 0.0),
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": (
                str(slot.get("gap_reason", "Expected crown position from inferred row spacing model.")) if status == "missing"
                else f"Expected crown position from inferred row spacing model in the {slot.get('location_description', 'current row')}."
            ),
            "triggering_features": [
                f"expected spacing {slot.get('expected_spacing_pixels', 0.0)} px",
                f"slot status {status}",
                f"occupancy class {slot.get('occupancy_class', status)}",
                f"occupancy score {slot.get('occupancy_score', 0.0)}",
                f"row confidence {slot.get('row_confidence', 0.0)}",
                f"local vigor baseline {slot.get('local_vigor_baseline', 0.0)}",
                f"neighbor comparison {slot.get('neighbor_comparison', '')}",
                f"neighbor support {slot.get('neighbor_support_count', 0)}",
            ],
            "exportable": True,
            "bed_id": str(slot.get("bed_id", "")),
            "row_id": str(slot.get("row_id", "")),
            "slot_status": status,
        })

    for gap in rgb.get("missing_gaps", []) if isinstance(rgb.get("missing_gaps"), list) else []:
        polygons.append({
            "id": str(gap.get("gap_id", f"gap_{len(polygons) + 1}")),
            "label": "Missing plant gap",
            "roi_kind": "gap",
            "points": _poly_from_bbox(gap),
            "stroke": "#ef4444",
            "fill": "rgba(239,68,68,0.18)",
            "source": "ai",
            "ai_confidence": float(gap.get("confidence", 0.0) or 0.0),
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": gap.get("reason", "Expected crown spacing indicates a missing planting position."),
            "triggering_features": [
                f"estimated missing count {gap.get('estimated_missing_count', 1)}",
                f"gap length {gap.get('gap_length_pixels', 0.0)} px",
                f"neighbor support {gap.get('neighbor_support_count', 0)}",
                f"occupancy score {gap.get('occupancy_score', 0.0)}",
                f"row confidence {gap.get('row_confidence', 0.0)}",
                f"local vigor baseline {gap.get('local_vigor_baseline', 0.0)}",
                f"neighbor comparison {gap.get('neighbor_comparison', '')}",
            ],
            "exportable": True,
            "bed_id": str(gap.get("bed_id", "")),
            "row_id": str(gap.get("row_id", "")),
        })

    for sparse in rgb.get("sparse_zones", []) if isinstance(rgb.get("sparse_zones"), list) else []:
        polygons.append({
            "id": str(sparse.get("sparse_zone_id", f"sparse_{len(polygons) + 1}")),
            "label": f"Sparse canopy zone: {sparse.get('priority', 'MEDIUM')}",
            "roi_kind": "sparse",
            "points": sparse.get("polygon") or _poly_from_bbox(sparse),
            "stroke": "#f472b6",
            "fill": "rgba(244,114,182,0.16)",
            "source": "ai",
            "ai_confidence": float(sparse.get("confidence", max(0.4, 1.0 - float(sparse.get("occupancy_ratio", 0.0) or 0.0))) or 0.0),
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": sparse.get("reason", "Sparse canopy occupancy relative to expected crown spacing."),
            "triggering_features": [
                f"occupancy ratio {sparse.get('occupancy_ratio', 0.0)}",
                f"weak ratio {sparse.get('weak_ratio', 0.0)}",
                f"missing slots {sparse.get('missing_slot_count', 0)}",
                f"evidence density {sparse.get('evidence_density', 0.0)}",
                f"row confidence {sparse.get('row_confidence', 0.0)}",
            ],
            "exportable": True,
            "bed_id": str(sparse.get("bed_id", "")),
            "row_id": str(sparse.get("row_id", "")),
        })

    for weed in rgb.get("weed_zones", []) if isinstance(rgb.get("weed_zones"), list) else []:
        polygons.append({
            "id": str(weed.get("weed_zone_id", f"weed_{len(polygons) + 1}")),
            "label": f"Weed pressure: {weed.get('pressure', 'medium')}",
            "roi_kind": "weed",
            "points": _poly_from_bbox(weed),
            "stroke": "#c084fc",
            "fill": "rgba(192,132,252,0.16)",
            "source": "ai",
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": "Green vegetation cluster detected outside planted strawberry bed occupancy.",
            "triggering_features": [
                f"weed pressure {weed.get('pressure', 'medium')}",
            ],
            "exportable": True,
        })

    for zone in rgb.get("concern_zones", []) if isinstance(rgb.get("concern_zones"), list) else []:
        polygons.append({
            "id": str(zone.get("zone_id", f"zone_{len(polygons) + 1}")),
            "label": f"{zone.get('priority', 'LOW')} inspection zone",
            "roi_kind": "zone",
            "points": zone.get("polygon") or _poly_from_bbox(zone),
            "stroke": "#fb7185",
            "fill": "rgba(251,113,133,0.16)",
            "source": "ai",
            "ai_confidence": float(zone.get("confidence", 0.0) or 0.0),
            "review_status": "draft",
            "correction_type": "none",
            "why_detected": zone.get("reason", "Multiple visible issue types cluster into one inspection zone."),
            "triggering_features": [
                f"row id {zone.get('row_id', '')}",
                f"zone shape {zone.get('zone_shape', 'row_aligned_operational_region')}",
                f"confidence {zone.get('confidence', 0.0)}",
                f"evidence density {zone.get('evidence_density', 0.0)}",
                f"review status {zone.get('review_status', 'needs_review')}",
                f"weak plants {zone.get('issue_counts', {}).get('weak_plants', 0)}",
                f"brown/dead crowns {zone.get('issue_counts', {}).get('brown_dead', 0)}",
                f"missing gaps {zone.get('issue_counts', {}).get('missing_gaps', 0)}",
                f"sparse zones {zone.get('issue_counts', {}).get('sparse_zones', 0)}",
                f"weak clusters {zone.get('issue_counts', {}).get('weak_clusters', 0)}",
            ],
            "exportable": True,
            "bed_id": str(zone.get("bed_id", "")),
            "row_id": str(zone.get("row_id", "")),
        })

    concern_area = 0.0
    high_priority = 0
    for zone in rgb.get("concern_zones", []) if isinstance(rgb.get("concern_zones"), list) else []:
        bbox = zone.get("bbox_xyxy", [])
        if isinstance(bbox, list) and len(bbox) >= 4:
            concern_area += max(0.0, (float(bbox[2]) - float(bbox[0])) * (float(bbox[3]) - float(bbox[1])))
        if zone.get("priority") == "HIGH":
            high_priority += 1
    affected_area_percent = round(min(100.0, concern_area / max(1.0, image_width * image_height) * 100.0), 1)
    priority = "HIGH" if high_priority else "MEDIUM" if int(counts.get("concern_zones", 0) or 0) else "LOW"

    evidence = {
        "status": rgb.get("status", "pending"),
        "bed_definition": rgb.get("bed_definition", "strawberry_plant_occupied_bed"),
        "bed_detection_policy": rgb.get("bed_detection_policy", "canopy_first_alignment"),
        "mulch_only_policy": rgb.get("mulch_only_policy", "reject_low_plant_density_regions"),
        "annotated_url": review_batch_url(rgb.get("annotated_path", "")),
        "bed_mask_url": review_batch_url(rgb.get("bed_mask_path", "")),
        "green_mask_url": review_batch_url(rgb.get("green_mask_path", "")),
        "occupancy_heatmap_url": review_batch_url(rgb.get("occupancy_heatmap_path", "")),
        "vigor_heatmap_url": review_batch_url(rgb.get("vigor_heatmap_path", "")),
        "report_summary_url": review_batch_url(rgb.get("report_summary_path", "")),
        "farmer_summary": rgb.get("farmer_summary", ""),
        "counts": counts,
        "beds": rgb.get("beds", []),
        "rows": rgb.get("rows", []),
        "plants": rgb.get("plants", []),
        "expected_positions": rgb.get("expected_positions", []),
        "missing_gaps": rgb.get("missing_gaps", []),
        "weak_clusters": rgb.get("weak_clusters", []),
        "sparse_zones": rgb.get("sparse_zones", []),
        "weed_zones": rgb.get("weed_zones", []),
        "concern_zones": rgb.get("concern_zones", []),
        "temporal_ready": rgb.get("temporal_ready", {}),
        "notes": rgb.get("notes", []),
    }
    stats = {
        "affected_area_percent": affected_area_percent,
        "priority": priority,
        "row_count": int(counts.get("rows", 0) or 0),
        "concern_zone_count": int(counts.get("concern_zones", 0) or 0),
        "sparse_zone_count": int(counts.get("sparse_zones", 0) or 0),
        "weak_plant_count": int(counts.get("weak_plants", 0) or 0),
        "missing_gap_count": int(counts.get("missing_gaps", 0) or 0),
        "weed_zone_count": int(counts.get("weed_zones", 0) or 0),
    }
    return evidence, polygons, stats


def _priority_for_risk(risk: str) -> str:
    lowered = str(risk or "").lower()
    if lowered in {"high", "review_recommended"}:
        return "HIGH"
    if lowered == "medium":
        return "MEDIUM"
    return "LOW"


def _spread_for_flags(flagged_count: int) -> str:
    if flagged_count <= 0:
        return "Localized"
    if flagged_count == 1:
        return "Focused"
    return "Distributed"


def _prompt_history(case_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    history: List[Dict[str, Any]] = []
    vllm = case_json.get("vllm", {}) if isinstance(case_json.get("vllm"), dict) else {}
    triage = vllm.get("local_triage")
    if isinstance(triage, dict):
        response = triage.get("normalized", {}).get("summary") or triage.get("visual_summary") or triage.get("error")
        if response:
            history.append({
                "id": f"triage_{case_json.get('case_id', 'item')}",
                "provider": "local",
                "prompt": triage.get("prompt", DEFAULT_LOCAL_PROMPT),
                "response": response,
                "created_at": triage.get("created_at", case_json.get("updated_at", _utc_now())),
            })
    for entry in vllm.get("local_prompts", []) if isinstance(vllm.get("local_prompts"), list) else []:
        history.append({
            "id": entry.get("id", _utc_now()),
            "provider": "local",
            "prompt": entry.get("prompt", ""),
            "response": entry.get("normalized", {}).get("summary") or entry.get("visual_summary") or json.dumps(entry.get("raw_json", {}), ensure_ascii=False),
            "created_at": entry.get("created_at", _utc_now()),
        })
    gpt54 = vllm.get("gpt54")
    if isinstance(gpt54, dict):
        response_payload = gpt54.get("response", {}) if isinstance(gpt54.get("response"), dict) else {}
        response = (
            gpt54.get("normalized", {}).get("diagnostic_summary")
            or response_payload.get("visual_summary")
            or response_payload.get("farmer_facing_summary")
            or response_payload.get("visible_field_structure")
            or response_payload.get("summary")
            or response_payload.get("diagnostic_summary")
            or response_payload.get("recommended_action")
            or json.dumps(response_payload, ensure_ascii=False)
        )
        history.append({
            "id": f"gpt54_{case_json.get('case_id', 'item')}",
            "provider": "chatgpt",
            "prompt": gpt54.get("prompt", ""),
            "response": response,
            "created_at": gpt54.get("created_at", case_json.get("updated_at", _utc_now())),
        })
    return history


def _recommended_action(class_counts: Dict[str, int], risk: str) -> str:
    lowered = str(risk or "").lower()
    if class_counts.get("flower", 0) > 0 and lowered in {"high", "review_recommended"}:
        return "rescan_48h"
    if lowered in {"high", "review_recommended"}:
        return "spray_zone_a"
    return "ignore"


def map_case_to_review_item(batch_id: str, item: Dict[str, Any], case_json: Dict[str, Any]) -> Dict[str, Any]:
    source_image = Path(case_json.get("source", {}).get("image_path", item.get("source_image_path", "")))
    image_width, image_height = _read_image_shape(source_image)
    rgb_evidence, rgb_polygons, rgb_stats = _build_rgb_evidence(case_json, image_width, image_height)
    leaf_evidence, leaf_polygons, triage_norm, leaf_stats = _build_leaf_evidence(case_json, image_width, image_height)
    fruit_evidence, fruit_polygons = _build_fruit_evidence(case_json, image_width, image_height)
    rgb_counts = rgb_evidence.get("counts", {}) if isinstance(rgb_evidence.get("counts"), dict) else {}
    vllm = case_json.get("vllm", {}) if isinstance(case_json.get("vllm"), dict) else {}
    gpt_record = vllm.get("gpt54", {}) if isinstance(vllm.get("gpt54"), dict) else {}
    openai_observation = gpt_record.get("response") if isinstance(gpt_record.get("response"), dict) else None

    if rgb_evidence.get("status") == "complete":
        risk = str(rgb_stats.get("priority", "LOW"))
        row_summaries = [str(row.get("summary", "")).strip() for row in rgb_evidence.get("rows", []) if str(row.get("summary", "")).strip()]
        disease = (
            row_summaries[0]
            if row_summaries
            else (
                f"Row-aware RGB triage: {rgb_counts.get('rows', 0)} row model(s), "
                f"{rgb_counts.get('sparse_zones', 0)} sparse zone(s), "
                f"{rgb_counts.get('missing_gaps', 0)} missing gap(s), "
                f"{rgb_counts.get('weak_plants', 0)} weak crown(s)."
            )
        )
        ai_polygons = rgb_polygons
        affected = float(rgb_stats.get("affected_area_percent", 0.0))
        row_consistency = [
            float(row.get("row_consistency_score", 0.0) or 0.0)
            for row in rgb_evidence.get("rows", [])
            if isinstance(row, dict)
        ]
        confidence = round(float(sum(row_consistency) / len(row_consistency)), 2) if row_consistency else (0.82 if rgb_counts.get("beds", 0) else 0.45)
        roi_data = {
            "leaf": f"{rgb_counts.get('rows', 0)} row axis model(s), {rgb_counts.get('plants', 0)} detected crown(s)",
            "flower": f"{rgb_counts.get('expected_positions', 0)} expected crown slot(s), {rgb_counts.get('missing_gaps', 0)} missing gap(s)",
            "fruit": f"{rgb_counts.get('weak_plants', 0)} weak/small crown marker(s), {rgb_counts.get('sparse_zones', 0)} sparse zone(s)",
            "ripeness": f"{rgb_counts.get('weed_zones', 0)} weed-pressure zone(s), {rgb_counts.get('brown_dead_crowns', 0)} brown/dead crown marker(s)",
        }
        recommended_action = item.get("recommended_action") or ("rescan_48h" if risk in {"HIGH", "MEDIUM"} else "ignore")
        zone_insight = {
            "affected_area_percent": affected,
            "cluster": row_summaries[0] if row_summaries else f"{rgb_counts.get('concern_zones', 0)} priority inspection zone(s)",
            "spread_direction": "Row occupancy decline + visible RGB clustering",
            "priority": risk,
        }
    else:
        risk = str(triage_norm.get("overall_risk") or "medium")
        summary = str(triage_norm.get("summary") or leaf_evidence.get("triage_summary") or case_json.get("leaf", {}).get("message", "Leaf evidence ready for review."))
        first_issue = ""
        for roi in leaf_evidence.get("rois", []):
            issue = str(roi.get("possible_issue", "")).strip()
            if issue and issue.lower() != "none":
                first_issue = issue
                break
        disease = first_issue or summary
        class_counts = fruit_evidence.get("class_counts", {})
        ripeness_bits = []
        for label in ("ripe_fruit", "unripe_fruit", "small_green", "large_green"):
            count = int(class_counts.get(label, 0) or 0)
            if count:
                ripeness_bits.append(f"{label}:{count}")
        ai_polygons = leaf_polygons + fruit_polygons
        affected = float(leaf_stats.get("affected_area_percent", 0.0))
        confidence = float(triage_norm.get("triage_confidence", 0.0) or 0.0)
        roi_data = {
            "leaf": f"{leaf_evidence.get('roi_count', 0)} segmented leaf ROI(s)",
            "flower": f"{int(class_counts.get('flower', 0) or 0)} flower detection(s)",
            "fruit": f"{sum(int(value or 0) for key, value in class_counts.items() if key != 'flower')} fruit detection(s)",
            "ripeness": ", ".join(ripeness_bits) if ripeness_bits else "No ripeness detections",
        }
        recommended_action = item.get("recommended_action") or _recommended_action(class_counts, risk)
        zone_insight = {
            "affected_area_percent": affected,
            "cluster": f"{leaf_evidence.get('roi_count', 0)} leaf ROI(s)",
            "spread_direction": _spread_for_flags(int(leaf_stats.get("flagged_count", 0) or 0)),
            "priority": _priority_for_risk(risk),
        }

    review_item = {
        "id": item["id"],
        "filename": item.get("filename", source_image.name),
        "image_url": review_batch_url(source_image),
        "image_width": image_width,
        "image_height": image_height,
        "review_status": item.get("review_status", "pending"),
        "ai_reasoning": {
            "disease": disease,
            "spread_risk": risk.replace("_", " ").title(),
            "affected_area_percent": affected,
            "confidence": confidence,
        },
        "zone_insight": zone_insight,
        "roi_data": roi_data,
        "ai_polygons": ai_polygons,
        "human_polygons": item.get("human_polygons", []),
        "recommended_action": item.get("recommended_action") or _recommended_action(class_counts, risk),
        "human_decision": item.get("human_decision", ""),
        "human_notes": item.get("human_notes", ""),
        "confidence_override": item.get("confidence_override", "none"),
        "openai_observation_status": item.get("openai_observation_status", "pending"),
        "export_task_requested": bool(item.get("export_task_requested", False)),
        "send_to_drone_requested": bool(item.get("send_to_drone_requested", False)),
        "corrective_prompt": item.get("corrective_prompt", ""),
        "corrective_input": item.get("corrective_input", ""),
        "prompt_history": _prompt_history(case_json),
        "openai_observation": openai_observation,
        "openai_observation_status": item.get("openai_observation_status", "pending"),
        "processing_state": "complete",
        "processing_error": "",
        "rgb_evidence": rgb_evidence,
        "leaf_evidence": leaf_evidence,
        "fruit_evidence": fruit_evidence,
        "source_type": item.get("source_type", "uploaded"),
        "source_image_path": item.get("source_image_path", str(source_image)),
    }
    return review_item


def build_placeholder_review_item(image_path: Path, filename: str, source_type: str = "uploaded") -> Dict[str, Any]:
    image_width, image_height = _read_image_shape(image_path)
    return {
        "id": image_path.stem + "_" + _utc_now().replace(":", "").replace("-", ""),
        "filename": filename,
        "image_url": review_batch_url(image_path),
        "image_width": image_width,
        "image_height": image_height,
        "review_status": "pending",
        "ai_reasoning": {
            "disease": "Awaiting real local triage",
            "spread_risk": "Pending",
            "affected_area_percent": 0.0,
            "confidence": 0.0,
        },
        "zone_insight": {
            "affected_area_percent": 0.0,
            "cluster": "Pending",
            "spread_direction": "Pending",
            "priority": "LOW",
        },
        "roi_data": {
            "leaf": "Pending leaf extraction",
            "flower": "Pending YOLO flower detection",
            "fruit": "Pending YOLO fruit detection",
            "ripeness": "Pending ripeness grouping",
        },
        "ai_polygons": [],
        "human_polygons": [],
        "recommended_action": "ignore",
        "human_decision": "",
        "human_notes": "",
        "confidence_override": "none",
        "export_task_requested": False,
        "send_to_drone_requested": False,
        "corrective_prompt": "",
        "corrective_input": "",
        "prompt_history": [],
        "openai_observation": None,
        "openai_observation_status": "pending",
        "processing_state": "pending",
        "processing_error": "",
        "leaf_evidence": {
            "status": "pending",
            "overlay_url": "",
            "mask_url": "",
            "roi_count": 0,
            "dino_embedding_count": 0,
            "feature_summary_url": "",
            "patch_summary_url": "",
            "triage_summary": "",
            "triage_risk": "",
            "rois": [],
        },
        "fruit_evidence": {
            "status": "pending",
            "overlay_url": "",
            "detection_count": 0,
            "class_counts": {},
            "sam_status": "pending",
            "sam_message": "",
            "sam_refined_count": 0,
            "detections": [],
        },
        "source_type": source_type,
        "source_image_path": str(image_path),
        "updated_at": _utc_now(),
    }


def refresh_batch_item_from_case(batch_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
    case_json = ensure_review_item_case(batch_id, item)
    review_item = map_case_to_review_item(batch_id, item, case_json)
    for key in (
        "review_status",
        "human_polygons",
        "final_evidence",
        "recommended_action",
        "human_decision",
        "human_notes",
        "confidence_override",
        "openai_observation_status",
        "export_task_requested",
        "send_to_drone_requested",
        "corrective_prompt",
        "corrective_input",
        "source_type",
        "source_image_path",
    ):
        if key in item and key not in {"source_type", "source_image_path"}:
            review_item[key] = item[key]
        elif key in {"source_type", "source_image_path"}:
            review_item[key] = item.get(key, review_item.get(key, ""))
    if item.get("final_evidence"):
        for key in ("ai_reasoning", "zone_insight", "roi_data", "rgb_evidence"):
            if key in item:
                review_item[key] = item[key]
    review_item["updated_at"] = _utc_now()
    return review_item


def run_review_item_prompt(batch_id: str, item: Dict[str, Any], provider: str, prompt: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    paths = initialize_review_case(batch_id, item)
    ensure_review_item_case(batch_id, item)
    if provider == "chatgpt":
        record, errors = run_chatgpt_prompt(paths.case_dir, prompt)
        response_payload = record.get("response", {}) if isinstance(record.get("response"), dict) else {}
        response_text = (
            record.get("normalized", {}).get("diagnostic_summary")
            or response_payload.get("visual_summary")
            or response_payload.get("farmer_facing_summary")
            or response_payload.get("visible_field_structure")
            or response_payload.get("summary")
            or response_payload.get("diagnostic_summary")
            or response_payload.get("recommended_action")
            or json.dumps(response_payload, ensure_ascii=False)
        )
        entry = {
            "id": f"gpt54_{_utc_now()}",
            "provider": "chatgpt",
            "prompt": prompt,
            "response": response_text,
            "created_at": _utc_now(),
        }
    else:
        record, errors = run_local_prompt(paths.case_dir, prompt)
        response_text = record.get("normalized", {}).get("summary") or record.get("visual_summary") or json.dumps(record.get("raw_json", {}), ensure_ascii=False)
        entry = {
            "id": f"local_{_utc_now()}",
            "provider": "local",
            "prompt": prompt,
            "response": response_text,
            "created_at": _utc_now(),
        }
    if errors:
        entry["response"] = f"{entry['response']}\nErrors: {', '.join(errors)}".strip()
    refreshed_case = load_case_json(paths.case_dir)
    refreshed_item = map_case_to_review_item(batch_id, item, refreshed_case)
    return entry, refreshed_item







