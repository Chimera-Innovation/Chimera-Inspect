"""Batch review API for the operator console."""

from __future__ import annotations

from typing import Dict, List

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.review_schemas import (
    ActionResponse,
    BatchCreateResponse,
    NavigationRequest,
    PromptRequest,
    PromptResponse,
    ReviewBatchDetail,
    ReviewBatchNavigateResponse,
    ReviewItem,
    ReviewItemUpdateRequest,
)
from strawberry.services.batch_review_store import (
    REVIEW_ROOT,
    append_prompt_entry,
    batch_detail,
    batch_summary,
    create_demo_batch,
    create_input_folder_batch,
    create_uploaded_batch,
    get_item,
    load_batch_state,
    mark_export_requested,
    mark_send_to_drone_requested,
    navigate,
    regenerate_polygons_from_corrections,
    update_item,
)

router = APIRouter(prefix="/api/review", tags=["review-console"])
REVIEW_BATCH_ROOT = REVIEW_ROOT


def _detail_or_404(batch_id: str) -> Dict[str, object]:
    try:
        return batch_detail(batch_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc


@router.post("/batches/upload", response_model=BatchCreateResponse)
async def upload_batch(files: List[UploadFile] = File(...)) -> BatchCreateResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    payload: List[tuple[str, bytes]] = []
    for file in files:
        if not file.filename:
            continue
        payload.append((file.filename, await file.read()))
    if not payload:
        raise HTTPException(status_code=400, detail="No valid image files uploaded")
    batch = create_uploaded_batch(payload)
    detail = batch_detail(batch["batch_id"])
    return BatchCreateResponse(**detail)


@router.post("/batches/demo", response_model=BatchCreateResponse)
def create_demo(count: int = 300) -> BatchCreateResponse:
    batch = create_demo_batch(count=count)
    detail = batch_detail(batch["batch_id"])
    return BatchCreateResponse(**detail)


@router.post("/batches/input", response_model=BatchCreateResponse)
def create_from_input_folder() -> BatchCreateResponse:
    try:
        batch = create_input_folder_batch()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    detail = batch_detail(batch["batch_id"])
    return BatchCreateResponse(**detail)


@router.get("/batches/{batch_id}", response_model=ReviewBatchDetail)
def get_batch(batch_id: str) -> ReviewBatchDetail:
    return ReviewBatchDetail(**_detail_or_404(batch_id))


@router.get("/batches/{batch_id}/items/{item_id}", response_model=ReviewItem)
def get_review_item(batch_id: str, item_id: str) -> ReviewItem:
    try:
        batch = load_batch_state(batch_id)
        item = get_item(batch, item_id)
        return ReviewItem(**item)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Item not found") from exc


@router.post("/batches/{batch_id}/items/{item_id}", response_model=ReviewItem)
def update_review_item(batch_id: str, item_id: str, request: ReviewItemUpdateRequest) -> ReviewItem:
    try:
        item = update_item(batch_id, item_id, request.model_dump(exclude_none=True))
        return ReviewItem(**item)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Item not found") from exc


@router.post("/batches/{batch_id}/navigate", response_model=ReviewBatchNavigateResponse)
def navigate_batch(batch_id: str, request: NavigationRequest) -> ReviewBatchNavigateResponse:
    direction = request.direction
    try:
        detail = navigate(batch_id, direction)
        return ReviewBatchNavigateResponse(**detail)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc


@router.post("/batches/{batch_id}/items/{item_id}/prompt", response_model=PromptResponse)
def prompt_review_item(batch_id: str, item_id: str, request: PromptRequest) -> PromptResponse:
    try:
        entry = append_prompt_entry(batch_id, item_id, request.provider, request.prompt)
        current = ReviewItem(**get_item(load_batch_state(batch_id), item_id))
        return PromptResponse(batch_id=batch_id, item_id=item_id, entry=entry, current_item=current)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Item not found") from exc


@router.post("/batches/{batch_id}/items/{item_id}/export-task", response_model=ActionResponse)
def export_task(batch_id: str, item_id: str) -> ActionResponse:
    try:
        item = ReviewItem(**mark_export_requested(batch_id, item_id))
        return ActionResponse(batch_id=batch_id, item_id=item_id, current_item=item, message="Task exported to local batch export queue.")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Item not found") from exc


@router.post("/batches/{batch_id}/items/{item_id}/regenerate-polygons", response_model=ActionResponse)
def regenerate_polygons(batch_id: str, item_id: str) -> ActionResponse:
    try:
        item = ReviewItem(**regenerate_polygons_from_corrections(batch_id, item_id))
        return ActionResponse(
            batch_id=batch_id,
            item_id=item_id,
            current_item=item,
            message="Final evidence rebuilt from operator-reviewed polygons. Rejected polygons remain audit-only.",
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Item not found") from exc


@router.post("/batches/{batch_id}/items/{item_id}/send-to-drone", response_model=ActionResponse)
def send_to_drone(batch_id: str, item_id: str) -> ActionResponse:
    try:
        item = ReviewItem(**mark_send_to_drone_requested(batch_id, item_id))
        return ActionResponse(batch_id=batch_id, item_id=item_id, current_item=item, message="Mock drone dispatch queued for operator follow-up.")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Batch not found") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Item not found") from exc
