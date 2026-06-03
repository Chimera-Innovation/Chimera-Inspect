"""Local JSON-backed storage for the batch review operator console."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from strawberry.services.review_batch_runtime import build_placeholder_review_item, refresh_batch_item_from_case, run_review_item_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
REVIEW_ROOT = REPO_ROOT / "review_batches"
INPUT_ROOT = REPO_ROOT / "input"
SEED_PATH = REPO_ROOT / "strawberry" / "review_seed_templates.json"
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEMO_VARIANTS = 12
RGB_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def ensure_review_root() -> None:
    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)


def batch_dir(batch_id: str) -> Path:
    return REVIEW_ROOT / batch_id


def images_dir(batch_id: str) -> Path:
    return batch_dir(batch_id) / "images"


def exports_dir(batch_id: str) -> Path:
    return batch_dir(batch_id) / "exports"


def state_path(batch_id: str) -> Path:
    return batch_dir(batch_id) / "batch.json"


def _utc_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


def _review_url(path: Path) -> str:
    try:
        relative = path.resolve().relative_to(REVIEW_ROOT.resolve())
    except ValueError:
        return ""
    return f"/review_batches/{relative.as_posix()}"


def _load_seed_templates() -> Dict[str, List[str]]:
    if not SEED_PATH.exists():
        return {
            "disease": ["Early blight", "Powdery mildew", "Leaf spot", "Nutrient stress"],
            "spread_risk": ["Low", "Medium", "High"],
            "cluster": ["Cluster A", "Cluster B", "Cluster C"],
            "spread_direction": ["East", "North-East", "South", "West"],
            "priority": ["LOW", "MEDIUM", "HIGH"],
        }
    return json.loads(SEED_PATH.read_text(encoding="utf-8"))


def _pick(values: List[str], seed: int) -> str:
    return values[seed % len(values)]


def _polygon(points: List[Tuple[float, float]], width: int, height: int) -> List[List[float]]:
    return [[round(width * x, 1), round(height * y, 1)] for x, y in points]


def _mock_ai_polygons(width: int, height: int, seed: int) -> List[Dict[str, Any]]:
    base = seed % 4
    return [
        {
            "id": f"ai_leaf_{seed}",
            "label": "Leaf ROI",
            "roi_kind": "leaf",
            "points": _polygon(
                [
                    (0.18 + base * 0.02, 0.28),
                    (0.33 + base * 0.02, 0.22),
                    (0.39 + base * 0.02, 0.37),
                    (0.27 + base * 0.02, 0.45),
                ],
                width,
                height,
            ),
            "stroke": "#60a5fa",
            "fill": "rgba(96,165,250,0.18)",
            "source": "ai",
        },
        {
            "id": f"ai_fruit_{seed}",
            "label": "Fruit ROI",
            "roi_kind": "fruit",
            "points": _polygon(
                [
                    (0.58, 0.52 + base * 0.015),
                    (0.73, 0.49 + base * 0.015),
                    (0.78, 0.65 + base * 0.015),
                    (0.61, 0.68 + base * 0.015),
                ],
                width,
                height,
            ),
            "stroke": "#f59e0b",
            "fill": "rgba(245,158,11,0.18)",
            "source": "ai",
        },
    ]


def _mock_item(image_path: Path, filename: str, item_index: int, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> Dict[str, Any]:
    templates = _load_seed_templates()
    disease = _pick(templates["disease"], item_index)
    spread = _pick(templates["spread_risk"], item_index + 1)
    cluster = _pick(templates["cluster"], item_index + 2)
    direction = _pick(templates["spread_direction"], item_index + 3)
    priority = _pick(templates["priority"], item_index + 4)
    affected = round(7 + ((item_index * 5) % 24) + 0.5, 1)
    confidence = round(0.61 + ((item_index * 7) % 30) / 100, 2)
    recommended = ["spray_zone_a", "rescan_48h", "ignore"][item_index % 3]
    return {
        "id": uuid.uuid4().hex,
        "filename": filename,
        "image_url": _review_url(image_path),
        "image_width": width,
        "image_height": height,
        "review_status": "pending",
        "ai_reasoning": {
            "disease": disease,
            "spread_risk": spread,
            "affected_area_percent": affected,
            "confidence": confidence,
        },
        "zone_insight": {
            "affected_area_percent": affected,
            "cluster": cluster,
            "spread_direction": direction,
            "priority": priority,
        },
        "roi_data": {
            "leaf": "Leaf ROI dominant",
            "flower": "Minor flower stress",
            "fruit": "Fruit cluster visible",
            "ripeness": "Mostly unripe",
        },
        "ai_polygons": _mock_ai_polygons(width, height, item_index),
        "human_polygons": [],
        "recommended_action": recommended,
        "human_decision": "",
        "human_notes": "",
        "confidence_override": "none",
        "export_task_requested": False,
        "send_to_drone_requested": False,
        "corrective_prompt": "",
        "corrective_input": "",
        "prompt_history": [
            {
                "id": uuid.uuid4().hex,
                "provider": "local",
                "prompt": "Summarize initial review context.",
                "response": f"Mock review suggests {disease.lower()} risk with {affected}% affected area and {spread.lower()} spread risk.",
                "created_at": _utc_now(),
            }
        ],
        "openai_observation": None,
        "openai_observation_status": "pending",
        "processing_state": "complete",
        "processing_error": "",
        "leaf_evidence": {
            "status": "mock",
            "overlay_url": "",
            "mask_url": "",
            "roi_count": 1,
            "dino_embedding_count": 1,
            "feature_summary_url": "",
            "patch_summary_url": "",
            "triage_summary": f"Mock local triage summary for {disease}.",
            "triage_risk": spread.lower(),
            "rois": [],
        },
        "fruit_evidence": {
            "status": "mock",
            "overlay_url": "",
            "detection_count": 1,
            "class_counts": {"ripe_fruit": 1 if item_index % 2 == 0 else 0, "flower": 1 if item_index % 5 == 0 else 0},
            "sam_status": "mock",
            "sam_message": "Mock evidence",
            "sam_refined_count": 0,
            "detections": [],
        },
        "source_type": "demo",
        "source_image_path": str(image_path),
        "updated_at": _utc_now(),
    }


def _build_demo_svg(target: Path, index: int) -> None:
    hue = 100 + (index % 40) * 2
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="hsl({hue}, 38%, 18%)"/>
      <stop offset="100%" stop-color="hsl({hue + 18}, 28%, 10%)"/>
    </linearGradient>
  </defs>
  <rect width="1280" height="720" fill="url(#bg)"/>
  <circle cx="{220 + (index % 7) * 120}" cy="{220 + (index % 5) * 56}" r="88" fill="rgba(126, 211, 33, 0.18)"/>
  <circle cx="{760 + (index % 6) * 56}" cy="{460 - (index % 4) * 42}" r="124" fill="rgba(252, 211, 77, 0.12)"/>
  <rect x="88" y="92" width="420" height="86" rx="18" fill="rgba(15, 23, 42, 0.52)"/>
  <text x="120" y="146" font-size="42" fill="#f8fafc" font-family="Arial, sans-serif">Mock Field Review #{index + 1}</text>
  <text x="120" y="198" font-size="26" fill="#cbd5e1" font-family="Arial, sans-serif">Upload real RGB imagery to replace this seeded demo batch.</text>
</svg>'''
    target.write_text(svg, encoding="utf-8")


def _progress(items: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    rows = list(items)
    reviewed = sum(1 for item in rows if item.get("review_status") == "reviewed")
    needs_attention = sum(1 for item in rows if item.get("review_status") == "needs_attention")
    pending = sum(1 for item in rows if item.get("review_status") == "pending")
    return {
        "total": len(rows),
        "reviewed": reviewed,
        "needs_attention": needs_attention,
        "pending": pending,
    }


def batch_summary(batch: Dict[str, Any]) -> Dict[str, Any]:
    items = batch.get("items", [])
    return {
        "batch_id": batch["batch_id"],
        "name": batch["name"],
        "total_items": len(items),
        "current_index": batch.get("current_index", 0),
        "progress": _progress(items),
        "items": [
            {
                "id": item["id"],
                "filename": item["filename"],
                "image_url": item["image_url"],
                "review_status": item["review_status"],
                "recommended_action": item["recommended_action"],
                "ai_confidence": item["ai_reasoning"]["confidence"],
            }
            for item in items
        ],
    }


def load_batch_state(batch_id: str) -> Dict[str, Any]:
    path = state_path(batch_id)
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def save_batch_state(batch_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(payload)
    payload["updated_at"] = _utc_now()
    state_path(batch_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def create_uploaded_batch(files: List[Tuple[str, bytes]]) -> Dict[str, Any]:
    ensure_review_root()
    batch_id = uuid.uuid4().hex
    images_dir(batch_id).mkdir(parents=True, exist_ok=True)
    exports_dir(batch_id).mkdir(parents=True, exist_ok=True)
    items = []
    for index, (filename, content) in enumerate(files):
        safe_name = f"{index:04d}_{Path(filename).name}"
        target = images_dir(batch_id) / safe_name
        target.write_bytes(content)
        items.append(build_placeholder_review_item(target, Path(filename).name, "uploaded"))
    batch = {
        "batch_id": batch_id,
        "name": f"Batch {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "current_index": 0,
        "items": items,
    }
    batch = save_batch_state(batch_id, batch)
    _materialize_item(batch_id, batch, 0)
    return batch


def _is_rgb_input_image(path: Path) -> bool:
    if path.suffix.lower() not in RGB_IMAGE_SUFFIXES:
        return False
    name = path.name.lower()
    if "_ms_" in name:
        return False
    return True


def create_input_folder_batch(input_root: Path = INPUT_ROOT) -> Dict[str, Any]:
    ensure_review_root()
    if not input_root.exists():
        raise FileNotFoundError(f"Input folder not found: {input_root}")

    source_images = sorted(path for path in input_root.rglob("*") if path.is_file() and _is_rgb_input_image(path))
    if not source_images:
        raise FileNotFoundError(f"No RGB image files found in input folder: {input_root}")

    batch_id = uuid.uuid4().hex
    images_dir(batch_id).mkdir(parents=True, exist_ok=True)
    exports_dir(batch_id).mkdir(parents=True, exist_ok=True)
    items = []
    for index, source_path in enumerate(source_images):
        safe_name = f"{index:04d}_{source_path.name}"
        target = images_dir(batch_id) / safe_name
        if not target.exists():
            shutil.copy2(source_path, target)
        items.append(build_placeholder_review_item(target, source_path.name, "input_folder"))

    batch = {
        "batch_id": batch_id,
        "name": f"Input Folder {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "current_index": 0,
        "items": items,
        "source": {
            "type": "input_folder",
            "path": str(input_root),
            "image_count": len(items),
        },
    }
    batch = save_batch_state(batch_id, batch)
    _materialize_item(batch_id, batch, 0)
    return batch


def create_demo_batch(count: int = 300) -> Dict[str, Any]:
    ensure_review_root()
    batch_id = uuid.uuid4().hex
    images_dir(batch_id).mkdir(parents=True, exist_ok=True)
    exports_dir(batch_id).mkdir(parents=True, exist_ok=True)

    demo_assets = []
    for variant in range(min(DEMO_VARIANTS, max(1, count))):
        filename = f"demo_variant_{variant + 1:02d}.svg"
        target = images_dir(batch_id) / filename
        _build_demo_svg(target, variant)
        demo_assets.append((filename, target))

    items = []
    for index in range(count):
        _, target = demo_assets[index % len(demo_assets)]
        filename = f"demo_field_frame_{index + 1:03d}.svg"
        items.append(_mock_item(target, filename, index))

    batch = {
        "batch_id": batch_id,
        "name": f"Demo Batch {count}",
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "current_index": 0,
        "items": items,
    }
    return save_batch_state(batch_id, batch)


def get_item(batch: Dict[str, Any], item_id: str) -> Dict[str, Any]:
    for item in batch.get("items", []):
        if item["id"] == item_id:
            return item
    raise KeyError(item_id)


def _materialize_item(batch_id: str, batch: Dict[str, Any], index: int) -> Dict[str, Any]:
    item = batch["items"][index]
    if item.get("source_type") == "demo":
        return item
    try:
        refreshed = refresh_batch_item_from_case(batch_id, item)
        batch["items"][index] = refreshed
    except Exception as exc:
        item["processing_state"] = "failed"
        item["processing_error"] = str(exc)
        item["ai_reasoning"] = {
            "disease": "Processing failed",
            "spread_risk": "Error",
            "affected_area_percent": 0.0,
            "confidence": 0.0,
        }
        item.setdefault("prompt_history", []).append(
            {
                "id": uuid.uuid4().hex,
                "provider": "local",
                "prompt": "Initial processing",
                "response": f"Processing failed: {exc}",
                "created_at": _utc_now(),
            }
        )
        batch["items"][index] = item
    save_batch_state(batch_id, batch)
    return batch["items"][index]


def batch_detail(batch_id: str) -> Dict[str, Any]:
    batch = load_batch_state(batch_id)
    index = max(0, min(batch.get("current_index", 0), len(batch.get("items", [])) - 1))
    if batch.get("items"):
        _materialize_item(batch_id, batch, index)
    return {
        "batch": batch_summary(batch),
        "current_item": batch["items"][index],
    }


def update_item(batch_id: str, item_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    batch = load_batch_state(batch_id)
    item = get_item(batch, item_id)
    for key, value in updates.items():
        if value is not None:
            item[key] = value
    save_batch_state(batch_id, batch)
    return item


def navigate(batch_id: str, direction: str) -> Dict[str, Any]:
    batch = load_batch_state(batch_id)
    current = batch.get("current_index", 0)
    if direction == "next":
        current = min(current + 1, len(batch.get("items", [])) - 1)
    else:
        current = max(current - 1, 0)
    batch["current_index"] = current
    if batch.get("items"):
        _materialize_item(batch_id, batch, current)
    save_batch_state(batch_id, batch)
    return {
        "batch": batch_summary(batch),
        "current_item": batch["items"][current],
    }


def append_prompt_entry(batch_id: str, item_id: str, provider: str, prompt: str) -> Dict[str, Any]:
    batch = load_batch_state(batch_id)
    item = get_item(batch, item_id)
    if item.get("source_type") == "demo":
        response = (
            f"{provider.upper()} mock analysis: {item['ai_reasoning']['disease']} remains the leading issue, "
            f"with {item['zone_insight']['affected_area_percent']}% coverage and {item['zone_insight']['priority']} priority."
        )
        entry = {
            "id": uuid.uuid4().hex,
            "provider": provider,
            "prompt": prompt,
            "response": response,
            "created_at": _utc_now(),
        }
        item.setdefault("prompt_history", []).append(entry)
        save_batch_state(batch_id, batch)
        return entry

    entry, refreshed_item = run_review_item_prompt(batch_id, item, provider, prompt)
    refreshed_item["human_polygons"] = item.get("human_polygons", refreshed_item.get("human_polygons", []))
    refreshed_item["review_status"] = item.get("review_status", refreshed_item.get("review_status", "pending"))
    refreshed_item["recommended_action"] = item.get("recommended_action", refreshed_item.get("recommended_action", "ignore"))
    refreshed_item["human_decision"] = item.get("human_decision", refreshed_item.get("human_decision", ""))
    refreshed_item["human_notes"] = item.get("human_notes", refreshed_item.get("human_notes", ""))
    refreshed_item["confidence_override"] = item.get("confidence_override", refreshed_item.get("confidence_override", "none"))
    refreshed_item["openai_observation_status"] = item.get("openai_observation_status", refreshed_item.get("openai_observation_status", "pending"))
    refreshed_item["export_task_requested"] = item.get("export_task_requested", False)
    refreshed_item["send_to_drone_requested"] = item.get("send_to_drone_requested", False)
    refreshed_item["corrective_prompt"] = item.get("corrective_prompt", prompt)
    refreshed_item["corrective_input"] = item.get("corrective_input", "")
    refreshed_item["source_type"] = item.get("source_type", "uploaded")
    refreshed_item["source_image_path"] = item.get("source_image_path", "")
    index = batch["items"].index(item)
    batch["items"][index] = refreshed_item
    save_batch_state(batch_id, batch)
    return entry


def _canonical_polygon_style(roi_kind: str) -> Tuple[str, str, str]:
    styles = {
        "bed": ("#38bdf8", "rgba(56,189,248,0.10)", "Corrected strawberry planted bed"),
        "row": ("#eab308", "rgba(234,179,8,0.10)", "Corrected row centerline"),
        "plant": ("#22c55e", "rgba(34,197,94,0.14)", "Corrected crown"),
        "chlorotic": ("#d9f99d", "rgba(217,249,157,0.20)", "Corrected chlorotic/small plant"),
        "expected": ("#60a5fa", "rgba(96,165,250,0.10)", "Corrected expected crown slot"),
        "gap": ("#ef4444", "rgba(239,68,68,0.18)", "Corrected missing gap"),
        "weak": ("#facc15", "rgba(250,204,21,0.18)", "Corrected weak plant"),
        "dead": ("#f97316", "rgba(249,115,22,0.20)", "Corrected brown/dead crown"),
        "sparse": ("#f472b6", "rgba(244,114,182,0.18)", "Corrected sparse canopy zone"),
        "weed": ("#c084fc", "rgba(192,132,252,0.18)", "Corrected weed zone"),
        "zone": ("#fb7185", "rgba(251,113,133,0.18)", "Corrected priority zone"),
    }
    return styles.get(roi_kind, ("#fb7185", "rgba(251,113,133,0.18)", "Corrected inspection zone"))


def _polygon_exportable(polygon: Dict[str, Any]) -> bool:
    return polygon.get("review_status") != "rejected" and polygon.get("exportable", True) is not False


def _polygon_bbox(polygon: Dict[str, Any]) -> Tuple[float, float, float, float] | None:
    points = polygon.get("points", [])
    if not isinstance(points, list) or len(points) < 3:
        return None
    try:
        xs = [float(point[0]) for point in points if isinstance(point, list) and len(point) >= 2]
        ys = [float(point[1]) for point in points if isinstance(point, list) and len(point) >= 2]
    except (TypeError, ValueError):
        return None
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_area(bbox: Tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _bbox_intersection_area(
    first: Tuple[float, float, float, float],
    second: Tuple[float, float, float, float],
) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def _human_overrides_ai(human_polygon: Dict[str, Any], ai_polygon: Dict[str, Any]) -> bool:
    if not _polygon_exportable(human_polygon):
        return False
    if human_polygon.get("original_polygon_id") and human_polygon.get("original_polygon_id") == ai_polygon.get("id"):
        return True
    human_bbox = _polygon_bbox(human_polygon)
    ai_bbox = _polygon_bbox(ai_polygon)
    if human_bbox is None or ai_bbox is None:
        return False
    intersection = _bbox_intersection_area(human_bbox, ai_bbox)
    if intersection <= 0:
        return False
    ai_area = _bbox_area(ai_bbox)
    human_area = _bbox_area(human_bbox)
    if ai_area <= 0 or human_area <= 0:
        return False
    return intersection / ai_area >= 0.35 or intersection / min(ai_area, human_area) >= 0.45


def _apply_human_overrides_to_ai(item: Dict[str, Any]) -> int:
    human_polygons = [polygon for polygon in item.get("human_polygons", []) if _polygon_exportable(polygon)]
    if not human_polygons:
        return 0
    overridden_count = 0
    for ai_polygon in item.get("ai_polygons", []):
        if not _polygon_exportable(ai_polygon):
            continue
        overriding_polygon = next((polygon for polygon in human_polygons if _human_overrides_ai(polygon, ai_polygon)), None)
        if overriding_polygon is None:
            ai_polygon.pop("overridden_by_polygon_id", None)
            continue
        ai_polygon["review_status"] = "rejected"
        ai_polygon["correction_type"] = "rejected"
        ai_polygon["exportable"] = False
        ai_polygon["overridden_by_polygon_id"] = overriding_polygon.get("id")
        ai_polygon["why_detected"] = "Operator correction superseded this generated polygon in the same region."
        overridden_count += 1
    return overridden_count


def _final_polygons(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    human_polygons = [polygon for polygon in item.get("human_polygons", []) if _polygon_exportable(polygon)]
    if human_polygons:
        return human_polygons
    return [
        polygon
        for polygon in item.get("ai_polygons", [])
        if polygon.get("review_status") == "accepted" and _polygon_exportable(polygon)
    ]


def _final_evidence_counts(polygons: List[Dict[str, Any]]) -> Dict[str, int]:
    return {
        "beds": sum(1 for row in polygons if row.get("roi_kind") == "bed"),
        "rows": sum(1 for row in polygons if row.get("roi_kind") == "row"),
        "plants": sum(1 for row in polygons if row.get("roi_kind") == "plant"),
        "chlorotic_plants": sum(1 for row in polygons if row.get("roi_kind") == "chlorotic"),
        "expected_positions": sum(1 for row in polygons if row.get("roi_kind") == "expected"),
        "missing_gaps": sum(1 for row in polygons if row.get("roi_kind") == "gap"),
        "weak_plants": sum(1 for row in polygons if row.get("roi_kind") == "weak"),
        "brown_dead_crowns": sum(1 for row in polygons if row.get("roi_kind") == "dead"),
        "sparse_zones": sum(1 for row in polygons if row.get("roi_kind") == "sparse"),
        "weed_zones": sum(1 for row in polygons if row.get("roi_kind") == "weed"),
        "concern_zones": sum(1 for row in polygons if row.get("roi_kind") == "zone"),
    }


def _priority_from_counts(counts: Dict[str, int]) -> str:
    if counts["concern_zones"] or counts["brown_dead_crowns"] or counts["missing_gaps"]:
        return "HIGH"
    if counts["weak_plants"] or counts["chlorotic_plants"] or counts["weed_zones"] or counts["sparse_zones"]:
        return "MEDIUM"
    return "LOW"


def _summary_from_counts(counts: Dict[str, int]) -> str:
    return (
        "Operator-reviewed RGB evidence: "
        f"{counts['beds']} strawberry planted bed(s), {counts['rows']} row axis model(s), {counts['plants']} crown(s), "
        f"{counts['chlorotic_plants']} chlorotic/small plant marker(s), "
        f"{counts['expected_positions']} expected slot(s), {counts['missing_gaps']} missing gap(s), "
        f"{counts['weak_plants']} weak plant marker(s), {counts['brown_dead_crowns']} brown/dead crown marker(s), "
        f"{counts['sparse_zones']} sparse canopy zone(s), {counts['weed_zones']} weed zone(s), {counts['concern_zones']} priority zone(s)."
    )


def _build_final_evidence(item: Dict[str, Any]) -> Dict[str, Any]:
    polygons = _final_polygons(item)
    counts = _final_evidence_counts(polygons)
    priority = _priority_from_counts(counts)
    summary = _summary_from_counts(counts)
    strawberry_bed_polygons = [polygon for polygon in polygons if polygon.get("roi_kind") == "bed"]
    return {
        "status": "ready" if polygons else "empty",
        "generated_at": _utc_now(),
        "source": "human_reviewed_polygons" if item.get("human_polygons") else "accepted_ai_polygons",
        "bed_definition": "strawberry_plant_occupied_bed",
        "strawberry_bed_feedback": {
            "operator_corrected_bed_count": len(strawberry_bed_polygons),
            "definition": "A strawberry bed is the planted crown/canopy row or zone, not exposed mulch.",
            "polygons": strawberry_bed_polygons,
        },
        "counts": counts,
        "priority": priority,
        "summary": summary,
        "recommended_action": item.get("recommended_action", "rescan_48h"),
        "human_decision": item.get("human_decision", ""),
        "human_notes": item.get("human_notes", ""),
        "polygons": polygons,
        "disclaimer": "RGB imagery prioritizes visible inspection zones; field verification is required before treatment decisions.",
    }


def regenerate_polygons_from_corrections(batch_id: str, item_id: str) -> Dict[str, Any]:
    batch = load_batch_state(batch_id)
    item = get_item(batch, item_id)
    human_polygons = item.get("human_polygons", [])
    if not human_polygons:
        item["final_evidence"] = _build_final_evidence(item)
        save_batch_state(batch_id, batch)
        return item

    reviewed_polygons = []
    for index, polygon in enumerate(human_polygons, start=1):
        roi_kind = str(polygon.get("roi_kind", "zone"))
        stroke, fill, default_label = _canonical_polygon_style(roi_kind)
        status = polygon.get("review_status") or "manual_added"
        if status == "draft":
            status = "manual_added"
        reviewed_polygons.append(
            {
                **polygon,
                "id": f"operator_{index:03d}_{roi_kind}",
                "label": polygon.get("label") or default_label,
                "roi_kind": roi_kind,
                "points": polygon.get("points", []),
                "stroke": stroke,
                "fill": fill,
                "source": "human",
                "human_confidence": polygon.get("human_confidence", 1.0),
                "review_status": status,
                "correction_type": polygon.get("correction_type") or "manual_add",
                "operator_id": polygon.get("operator_id") or "local_operator",
                "timestamp": polygon.get("timestamp") or _utc_now(),
                "exportable": polygon.get("exportable", True),
                "feedback_domain": "strawberry_bed" if roi_kind == "bed" else polygon.get("feedback_domain", "rgb_inspection"),
                "bed_definition": "strawberry_plant_occupied_bed" if roi_kind == "bed" else polygon.get("bed_definition", ""),
                "why_detected": polygon.get("why_detected") or (
                    "Operator redefined this as the plant-occupied strawberry bed, not bare mulch."
                    if roi_kind == "bed"
                    else ""
                ),
            }
        )

    item["human_polygons"] = reviewed_polygons
    overridden_count = _apply_human_overrides_to_ai(item)
    item["final_evidence"] = _build_final_evidence(item)
    item["final_evidence"]["overridden_ai_polygon_count"] = overridden_count
    counts = item["final_evidence"]["counts"]
    priority = item["final_evidence"]["priority"]
    summary = item["final_evidence"]["summary"]

    item["ai_reasoning"] = {
        "disease": summary,
        "spread_risk": priority.title(),
        "affected_area_percent": item.get("zone_insight", {}).get("affected_area_percent", 0.0),
        "confidence": 1.0,
    }
    item["zone_insight"] = {
        "affected_area_percent": item.get("zone_insight", {}).get("affected_area_percent", 0.0),
        "cluster": f"{counts['concern_zones']} operator priority zone(s)",
        "spread_direction": "Operator corrected",
        "priority": priority,
    }
    item["roi_data"] = {
        "leaf": f"{counts['beds']} strawberry planted bed(s), {counts['plants']} plant crown(s), {counts['chlorotic_plants']} chlorotic/small plant marker(s)",
        "flower": f"{counts['missing_gaps']} missing plant gap(s)",
        "fruit": f"{counts['weak_plants']} weak/small plant marker(s), {counts['chlorotic_plants']} chlorotic/small plant marker(s)",
        "ripeness": f"{counts['weed_zones']} weed zone(s), {counts['brown_dead_crowns']} brown/dead crown marker(s)",
    }
    rgb_evidence = item.setdefault("rgb_evidence", {})
    if isinstance(rgb_evidence, dict):
        rgb_evidence["counts"] = counts
        rgb_evidence["farmer_summary"] = summary
        rgb_evidence["status"] = "operator_corrected"
    item.setdefault("prompt_history", []).append(
        {
            "id": uuid.uuid4().hex,
            "provider": "local",
            "prompt": "Regenerate polygons from operator corrections.",
            "response": summary,
            "created_at": _utc_now(),
        }
    )
    item["updated_at"] = _utc_now()
    save_batch_state(batch_id, batch)
    return item


def mark_export_requested(batch_id: str, item_id: str) -> Dict[str, Any]:
    batch = load_batch_state(batch_id)
    item = get_item(batch, item_id)
    item["export_task_requested"] = True
    item["final_evidence"] = _build_final_evidence(item)
    exports_dir(batch_id).mkdir(parents=True, exist_ok=True)
    (exports_dir(batch_id) / f"{item_id}.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
    save_batch_state(batch_id, batch)
    return item


def mark_send_to_drone_requested(batch_id: str, item_id: str) -> Dict[str, Any]:
    batch = load_batch_state(batch_id)
    item = get_item(batch, item_id)
    item["send_to_drone_requested"] = True
    save_batch_state(batch_id, batch)
    return item
