"""FastAPI entrypoint for the Chimera Inspect post-descent anomaly engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import yaml
from fastapi import FastAPI, HTTPException

from level_c_app.api.schemas import AnalyzeDescentRequest, AnalyzeDescentResponse, LlavaResult, RegionResult
from level_c_app.classify.dinov2_embed import build_dino_embedder
from level_c_app.classify.features import compute_visual_findings
from level_c_app.classify.score import build_region_scorer
from level_c_app.classify.thresholds import FlagDecision, should_flag_region
from level_c_app.intake.quality import assess_frame_quality
from level_c_app.intake.select_frame import select_sharpest_frame
from level_c_app.reason.llava_client import build_llava_client
from level_c_app.reason.prompts import build_llava_prompt
from level_c_app.segment.mask_filter import filter_masks
from level_c_app.segment.region_ranker import RankedRegion, rank_regions
from level_c_app.segment.sam_runner import build_sam_runner
from level_c_app.similarity.embedding_store import append_manifest_row, normalize_embedding, save_embedding
from level_c_app.similarity.search import build_or_load_similarity_backend, query_similar_regions
from level_c_app.storage.paths import ArtifactPaths, get_artifact_paths
from level_c_app.storage.save_artifacts import (
    save_binary_mask,
    save_crop,
    save_overlay,
    save_rejected_frame,
    save_result_json,
    save_selected_frame,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path("/mnt/d/Chimera-Inspect")
SETTINGS_PATH = APP_ROOT / "config" / "settings.yaml"
if not SETTINGS_PATH.exists():
    SETTINGS_PATH = APP_ROOT / "level_c_app" / "config" / "settings.yaml"


def load_settings() -> Dict[str, Any]:
    """Load YAML configuration for threshold-driven behavior."""

    with SETTINGS_PATH.open("r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj) or {}


app = FastAPI(title="Chimera Inspect", version="0.1.0", description="Post-descent anomaly analysis engine for agricultural UAV imagery. Chimera Inspect selects the best descent frame, extracts candidate regions, scores and ranks anomalous zones, optionally reasons over the top flagged regions, retrieves similar prior cases, and saves a structured anomaly report.")


@app.get("/health")
def health() -> Dict[str, str]:
    """Simple health endpoint."""

    return {"status": "ok"}



def _build_rejected_response(
    polygon_id: str,
    frame_id: str,
    selected_frame_path: str | None,
    reason: str,
    saved_result_path: str | None = None,
) -> AnalyzeDescentResponse:
    return AnalyzeDescentResponse(
        polygon_id=polygon_id,
        frame_id=frame_id,
        selected_frame_path=selected_frame_path,
        status="rejected",
        rejection_reason=reason,
        best_regions=[],
        saved_result_path=saved_result_path,
    )



def _default_llava_result() -> LlavaResult:
    return LlavaResult(called=False, visual_summary=None, issue_categories=[], raw_json=None)



def _load_image(image_path: str) -> Any:
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail=f"Unreadable image: {image_path}")
    return image



def _current_source(polygon_id: str, frame_id: str) -> str:
    """Return a stable source identifier for one analyzed frame."""

    return f"{polygon_id}:{frame_id}"



def _collect_region_results(
    image: Any,
    ranked_regions: List[RankedRegion],
    request: AnalyzeDescentRequest,
    settings: Dict[str, Any],
    paths: ArtifactPaths,
    frame_id: str,
) -> Tuple[List[RegionResult], List[Tuple[int, FlagDecision]], List[Dict[str, Any]]]:
    """Build region results, save embeddings, and append manifest rows."""

    embedder = build_dino_embedder(settings)
    scorer = build_region_scorer(settings)
    region_results: List[RegionResult] = []
    flagged: List[Tuple[int, FlagDecision]] = []
    similarity_contexts: List[Dict[str, Any]] = []
    similarity_enabled = bool(settings.get("similarity_enabled", True))
    min_index_confidence = float(settings.get("similarity_min_confidence_to_index", 0.0))
    current_source = _current_source(request.metadata.polygon_id, frame_id)

    for index, ranked in enumerate(ranked_regions, start=1):
        region = ranked.region
        region_name = f"{Path(request.metadata.polygon_id).stem}_{region.region_id}"
        crop_path = save_crop(image, region.bbox_xyxy, region_name, paths)
        mask_path = save_binary_mask(region.mask, region_name, paths)
        overlay_path = save_overlay(image, region.mask, region_name, paths)

        findings = compute_visual_findings(image, region.mask)
        crop_image = cv2.imread(crop_path, cv2.IMREAD_COLOR)
        embedding = embedder.embed(crop_image if crop_image is not None else image)
        normalized_embedding = normalize_embedding(embedding)

        crop_prediction = scorer.predict_crop(normalized_embedding, findings, request.metadata.crop_hint)
        symptom_prediction = scorer.predict_symptom(normalized_embedding, findings)

        flag_decision = should_flag_region(
            crop_prediction=crop_prediction,
            symptom_prediction=symptom_prediction,
            mask_quality=region.mask_quality,
            min_crop_confidence_for_flag=settings["min_crop_confidence_for_flag"],
            min_symptom_confidence_for_flag=settings["min_symptom_confidence_for_flag"],
            min_mask_quality_for_flag=settings["min_mask_quality_for_flag"],
        )
        if flag_decision.flagged:
            flagged.append((index - 1, flag_decision))

        region_result = RegionResult(
            region_id=region.region_id,
            bbox_xyxy=region.bbox_xyxy,
            mask_area_ratio=region.area_ratio,
            mask_quality=region.mask_quality,
            crop_prediction=crop_prediction,
            symptom_prediction=symptom_prediction,
            visual_findings=findings,
            crop_path=crop_path,
            mask_path=mask_path,
            overlay_path=overlay_path,
            llava=_default_llava_result(),
        )
        region_results.append(region_result)

        context: Dict[str, Any] = {
            "result_index": index - 1,
            "query_region_id": region_name,
            "embedding": normalized_embedding,
            "crop_label": crop_prediction.label,
            "symptom_label": symptom_prediction.label,
            "source": current_source,
        }
        if similarity_enabled and crop_prediction.confidence >= min_index_confidence:
            manifest_row = {
                "region_id": region_name,
                "crop_label": crop_prediction.label,
                "symptom_label": symptom_prediction.label,
                "crop_confidence": crop_prediction.confidence,
                "symptom_confidence": symptom_prediction.confidence,
                "crop_path": crop_path,
                "mask_path": mask_path,
                "overlay_path": overlay_path,
                "polygon_id": request.metadata.polygon_id,
                "frame_id": frame_id,
                "source": current_source,
                "approved": True,
                "visual_findings": findings.model_dump(),
            }
            try:
                embedding_path = save_embedding(region_name, normalized_embedding, paths, manifest_row)
                manifest_row["embedding_path"] = embedding_path
                append_manifest_row(str(paths.manifest_path), manifest_row)
                context["embedding_path"] = embedding_path
            except Exception:
                context["embedding_path"] = None
        similarity_contexts.append(context)

    return region_results, flagged, similarity_contexts


@app.post("/analyze_descent", response_model=AnalyzeDescentResponse, summary="Analyze Descent Anomalies", description="Run the fixed Chimera Inspect post-descent anomaly pipeline end to end.")
def analyze_descent(request: AnalyzeDescentRequest) -> AnalyzeDescentResponse:
    """Run the fixed Chimera Inspect post-descent anomaly pipeline end to end."""

    settings = load_settings()
    paths = get_artifact_paths(APP_ROOT)

    try:
        selected_frame_path, frame_id = select_sharpest_frame(request.image_paths)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    quality = assess_frame_quality(
        image_path=selected_frame_path,
        min_laplacian_variance=settings["min_laplacian_variance"],
        min_brightness=settings["min_brightness"],
        max_brightness=settings["max_brightness"],
    )

    if not quality.passed:
        rejected_copy = save_rejected_frame(selected_frame_path, frame_id, paths)
        response = _build_rejected_response(
            polygon_id=request.metadata.polygon_id,
            frame_id=frame_id,
            selected_frame_path=rejected_copy,
            reason=quality.reason or "rejected",
        )
        saved_result_path = save_result_json(
            response.model_dump(),
            f"{request.metadata.polygon_id}_{frame_id}_rejected",
            paths,
        )
        response.saved_result_path = saved_result_path
        return response

    selected_copy = save_selected_frame(selected_frame_path, frame_id, paths)
    image = _load_image(selected_frame_path)

    sam_runner = build_sam_runner(settings)
    raw_masks = sam_runner.segment(selected_frame_path)
    overlay_name = f"{request.metadata.polygon_id}_{frame_id}_full_overlay"
    if raw_masks:
        combined_mask = raw_masks[0].mask.copy()
        for candidate in raw_masks[1:]:
            combined_mask = combined_mask | candidate.mask
        save_overlay(image, combined_mask, overlay_name, paths)

    filtered_regions = filter_masks(
        image=image,
        candidates=raw_masks,
        min_mask_area_ratio=settings["min_mask_area_ratio"],
        max_mask_area_ratio=settings["max_mask_area_ratio"],
        max_fragmentation_score=settings["max_fragmentation_score"],
    )
    ranked_regions = rank_regions(
        regions=filtered_regions,
        max_regions_after_filter=settings["max_regions_after_filter"],
        min_region_rank_score=settings["min_region_rank_score"],
    )

    region_results, flagged_regions, similarity_contexts = _collect_region_results(
        image=image,
        ranked_regions=ranked_regions,
        request=request,
        settings=settings,
        paths=paths,
        frame_id=frame_id,
    )

    if bool(settings.get("similarity_enabled", True)):
        try:
            backend, manifest_records = build_or_load_similarity_backend(settings, paths)
            similarity_top_k = int(settings.get("similarity_top_k", 3))
            same_crop_only = bool(settings.get("similarity_filter_same_crop_only", False))
            current_source = _current_source(request.metadata.polygon_id, frame_id)
            for context in similarity_contexts:
                filters: Dict[str, Any] = {"exclude_source": current_source}
                if same_crop_only:
                    filters["crop_label"] = context["crop_label"]
                region_results[context["result_index"]].similar_regions = query_similar_regions(
                    query_embedding=context["embedding"],
                    manifest_records=manifest_records,
                    backend=backend,
                    top_k=similarity_top_k,
                    filters=filters,
                    exclude_region_id=context["query_region_id"],
                )
        except Exception:
            for region_result in region_results:
                region_result.similar_regions = []

    flagged_regions.sort(key=lambda item: item[1].priority_score, reverse=True)
    llava_limit = settings["max_regions_for_llava"]
    llava_client = build_llava_client(settings)
    llava_candidate_indices: List[int] = []
    seen_indices: set[int] = set()

    for region_index, _decision in flagged_regions:
        if region_index in seen_indices:
            continue
        llava_candidate_indices.append(region_index)
        seen_indices.add(region_index)
        if len(llava_candidate_indices) >= llava_limit:
            break

    if len(llava_candidate_indices) < llava_limit:
        for region_index in range(len(region_results)):
            if region_index in seen_indices:
                continue
            llava_candidate_indices.append(region_index)
            seen_indices.add(region_index)
            if len(llava_candidate_indices) >= llava_limit:
                break

    for region_index in llava_candidate_indices:
        region = region_results[region_index]
        prompt = build_llava_prompt(
            crop_label=region.crop_prediction.label,
            symptom_label=region.symptom_prediction.label,
        )
        if region.crop_path is None:
            continue
        region.llava = llava_client.analyze_region(region.crop_path, prompt)

    status = "ok"
    if raw_masks and not region_results:
        status = "partial"
    if not raw_masks:
        status = "partial"

    response = AnalyzeDescentResponse(
        polygon_id=request.metadata.polygon_id,
        frame_id=frame_id,
        selected_frame_path=selected_copy,
        status=status,
        rejection_reason=None,
        best_regions=region_results,
        saved_result_path=None,
    )
    saved_result_path = save_result_json(
        response.model_dump(),
        f"{request.metadata.polygon_id}_{frame_id}_result",
        paths,
    )
    response.saved_result_path = saved_result_path
    return response




