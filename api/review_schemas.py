"""Schemas for the batch review operator console."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

ReviewStatus = Literal["pending", "needs_attention", "reviewed"]
RecommendedAction = Literal["spray_zone_a", "rescan_48h", "ignore"]
ConfidenceOverride = Literal["none", "increase", "decrease", "reject"]
RoiKind = Literal["bed", "row", "plant", "chlorotic", "expected", "gap", "weak", "dead", "sparse", "weed", "zone", "leaf", "flower", "fruit", "ripeness"]
ObservationStatus = Literal["pending", "accepted", "rejected"]
PolygonReviewStatus = Literal["draft", "accepted", "edited", "rejected", "manual_added", "needs_review"]
CorrectionType = Literal["none", "human_confirmed", "geometry_edit", "label_edit", "manual_add", "rejected", "duplicated", "propagated"]


class PolygonRegion(BaseModel):
    id: str
    label: str
    roi_kind: RoiKind
    points: List[List[float]] = Field(default_factory=list)
    stroke: str
    fill: str
    source: Literal["ai", "human"]
    ai_confidence: float = 0.0
    human_confidence: Optional[float] = None
    review_status: PolygonReviewStatus = "draft"
    correction_type: CorrectionType = "none"
    operator_id: str = ""
    timestamp: str = ""
    why_detected: str = ""
    triggering_features: List[str] = Field(default_factory=list)
    exportable: bool = True
    original_polygon_id: Optional[str] = None
    overridden_by_polygon_id: Optional[str] = None
    feedback_domain: str = ""
    bed_definition: str = ""
    bed_id: str = ""
    row_id: str = ""
    slot_status: str = ""
    propagated_from_polygon_id: Optional[str] = None


class AiReasoning(BaseModel):
    disease: str
    spread_risk: str
    affected_area_percent: float
    confidence: float


class ZoneInsight(BaseModel):
    affected_area_percent: float
    cluster: str
    spread_direction: str
    priority: str


class RoiData(BaseModel):
    leaf: str
    flower: str
    fruit: str
    ripeness: str


class PromptAuditEntry(BaseModel):
    id: str
    provider: Literal["local", "chatgpt"]
    prompt: str
    response: str
    created_at: str


class LeafRoiEvidence(BaseModel):
    roi_id: str
    bbox_xyxy: List[float] = Field(default_factory=list)
    tight_crop_url: str = ""
    context_crop_url: str = ""
    mask_url: str = ""
    possible_issue: str = ""
    evidence_summary: str = ""
    review_recommended: bool = False
    status: str = ""
    confidence: float = 0.0
    morphology_summary: str = ""


class LeafEvidence(BaseModel):
    status: str = "pending"
    overlay_url: str = ""
    mask_url: str = ""
    roi_count: int = 0
    dino_embedding_count: int = 0
    feature_summary_url: str = ""
    patch_summary_url: str = ""
    triage_summary: str = ""
    triage_risk: str = ""
    rois: List[LeafRoiEvidence] = Field(default_factory=list)


class FruitDetection(BaseModel):
    instance_id: str
    class_name: str
    class_id: int
    confidence: float = 0.0
    bbox_xyxy: List[float] = Field(default_factory=list)
    crop_url: str = ""
    mask_url: str = ""
    source: str = "yolo"


class FruitEvidence(BaseModel):
    status: str = "pending"
    overlay_url: str = ""
    detection_count: int = 0
    class_counts: Dict[str, int] = Field(default_factory=dict)
    sam_status: str = "pending"
    sam_message: str = ""
    sam_refined_count: int = 0
    detections: List[FruitDetection] = Field(default_factory=list)


class RgbEvidence(BaseModel):
    status: str = "pending"
    bed_definition: str = ""
    bed_detection_policy: str = ""
    mulch_only_policy: str = ""
    annotated_url: str = ""
    bed_mask_url: str = ""
    green_mask_url: str = ""
    occupancy_heatmap_url: str = ""
    vigor_heatmap_url: str = ""
    report_summary_url: str = ""
    farmer_summary: str = ""
    counts: Dict[str, int] = Field(default_factory=dict)
    beds: List[Dict[str, object]] = Field(default_factory=list)
    rows: List[Dict[str, object]] = Field(default_factory=list)
    plants: List[Dict[str, object]] = Field(default_factory=list)
    expected_positions: List[Dict[str, object]] = Field(default_factory=list)
    missing_gaps: List[Dict[str, object]] = Field(default_factory=list)
    weak_clusters: List[Dict[str, object]] = Field(default_factory=list)
    sparse_zones: List[Dict[str, object]] = Field(default_factory=list)
    weed_zones: List[Dict[str, object]] = Field(default_factory=list)
    concern_zones: List[Dict[str, object]] = Field(default_factory=list)
    temporal_ready: Dict[str, object] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)


class ReviewItem(BaseModel):
    id: str
    filename: str
    image_url: str
    image_width: int
    image_height: int
    review_status: ReviewStatus
    ai_reasoning: AiReasoning
    zone_insight: ZoneInsight
    roi_data: RoiData
    ai_polygons: List[PolygonRegion] = Field(default_factory=list)
    human_polygons: List[PolygonRegion] = Field(default_factory=list)
    recommended_action: RecommendedAction
    human_decision: str = ""
    human_notes: str = ""
    confidence_override: ConfidenceOverride = "none"
    export_task_requested: bool = False
    send_to_drone_requested: bool = False
    corrective_prompt: str = ""
    corrective_input: str = ""
    prompt_history: List[PromptAuditEntry] = Field(default_factory=list)
    openai_observation: Optional[Dict[str, object]] = None
    openai_observation_status: ObservationStatus = "pending"
    processing_state: str = "pending"
    processing_error: str = ""
    final_evidence: Optional[Dict[str, object]] = None
    rgb_evidence: Optional[RgbEvidence] = None
    leaf_evidence: Optional[LeafEvidence] = None
    fruit_evidence: Optional[FruitEvidence] = None


class ReviewItemSummary(BaseModel):
    id: str
    filename: str
    image_url: str
    review_status: ReviewStatus
    recommended_action: RecommendedAction
    ai_confidence: float


class BatchProgress(BaseModel):
    total: int
    reviewed: int
    needs_attention: int
    pending: int


class ReviewBatch(BaseModel):
    batch_id: str
    name: str
    total_items: int
    current_index: int
    progress: BatchProgress
    items: List[ReviewItemSummary]


class ReviewBatchDetail(BaseModel):
    batch: ReviewBatch
    current_item: ReviewItem


class BatchCreateResponse(BaseModel):
    batch: ReviewBatch
    current_item: ReviewItem


class ReviewItemUpdateRequest(BaseModel):
    review_status: Optional[ReviewStatus] = None
    ai_polygons: Optional[List[PolygonRegion]] = None
    human_polygons: Optional[List[PolygonRegion]] = None
    final_evidence: Optional[Dict[str, object]] = None
    recommended_action: Optional[RecommendedAction] = None
    human_decision: Optional[str] = None
    human_notes: Optional[str] = None
    confidence_override: Optional[ConfidenceOverride] = None
    corrective_prompt: Optional[str] = None
    corrective_input: Optional[str] = None
    openai_observation_status: Optional[ObservationStatus] = None


class NavigationRequest(BaseModel):
    direction: Literal["next", "back"]


class ReviewBatchNavigateResponse(BaseModel):
    batch: ReviewBatch
    current_item: ReviewItem


class PromptRequest(BaseModel):
    prompt: str
    provider: Literal["local", "chatgpt"] = "local"


class PromptResponse(BaseModel):
    batch_id: str
    item_id: str
    entry: PromptAuditEntry
    current_item: ReviewItem


class ActionResponse(BaseModel):
    batch_id: str
    item_id: str
    current_item: ReviewItem
    message: str
