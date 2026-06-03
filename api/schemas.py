"""Pydantic schemas for the Chimera Inspect post-descent anomaly API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ImageMetadata(BaseModel):
    """Metadata describing the descent capture context."""

    polygon_id: str
    crop_hint: Optional[str] = None
    timestamp: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude_ft: Optional[float] = None
    camera_mode: Optional[str] = None


class AnalyzeDescentRequest(BaseModel):
    """Request payload for analyzing one or more post-descent images."""

    image_paths: List[str] = Field(..., min_length=1)
    metadata: ImageMetadata


class VisualFindings(BaseModel):
    """Low-level visual signals extracted from a region."""

    yellow_ratio: float
    brown_ratio: float
    spot_count: int
    edge_burn_score: float
    texture_anomaly_score: float
    green_uniformity_score: float
    synthetic_ndvi_score: float


class Prediction(BaseModel):
    """Simple label-confidence prediction."""

    label: str
    confidence: float


class LlavaResult(BaseModel):
    """Optional reasoning output from LLaVA."""

    called: bool
    visual_summary: Optional[str]
    issue_categories: List[str]
    raw_json: Optional[Dict[str, Any]]


class SimilarRegionMatch(BaseModel):
    """Nearest visually similar prior region match."""

    region_id: str
    score: float
    crop_label: Optional[str] = None
    symptom_label: Optional[str] = None
    crop_path: Optional[str] = None
    embedding_path: Optional[str] = None


class RegionResult(BaseModel):
    """Structured result for one accepted region."""

    region_id: str
    bbox_xyxy: List[int]
    mask_area_ratio: float
    mask_quality: float
    crop_prediction: Prediction
    symptom_prediction: Prediction
    visual_findings: VisualFindings
    crop_path: Optional[str]
    mask_path: Optional[str]
    overlay_path: Optional[str]
    llava: LlavaResult
    similar_regions: List[SimilarRegionMatch] = Field(default_factory=list)


class AnalyzeDescentResponse(BaseModel):
    """Top-level response for the post-descent anomaly workflow."""

    polygon_id: str
    frame_id: str
    selected_frame_path: Optional[str]
    status: Literal["ok", "rejected", "partial"]
    rejection_reason: Optional[str]
    best_regions: List[RegionResult]
    saved_result_path: Optional[str]

class UploadResponse(BaseModel):
    """Response for new case upload."""

    case_id: str
    filename: str
    image_url: str


class ProcessResponse(BaseModel):
    """Response for case processing."""

    case_id: str
    status: str
    case: Dict[str, Any]


class PromptRequest(BaseModel):
    """Prompt payload for local or GPT escalation."""

    prompt: str


class PromptResponse(BaseModel):
    """Prompt response wrapper."""

    case_id: str
    result: Dict[str, Any]
    errors: List[str]


class ReviewRequest(BaseModel):
    """Human review decision payload."""

    decision: Literal["approved", "rejected", "needs_review", "pending"]
    notes: Optional[str] = None
