export type ReviewStatus = "pending" | "needs_attention" | "reviewed";
export type RecommendedAction = "spray_zone_a" | "rescan_48h" | "ignore";
export type ConfidenceOverride = "none" | "increase" | "decrease" | "reject";
export type RoiKind = "bed" | "row" | "plant" | "chlorotic" | "expected" | "gap" | "weak" | "dead" | "sparse" | "weed" | "zone" | "leaf" | "flower" | "fruit" | "ripeness";
export type ActiveRoi = RoiKind | "all";
export type ObservationStatus = "pending" | "accepted" | "rejected";
export type PolygonReviewStatus = "draft" | "accepted" | "edited" | "rejected" | "manual_added" | "needs_review";
export type CorrectionType = "none" | "human_confirmed" | "geometry_edit" | "label_edit" | "manual_add" | "rejected" | "duplicated" | "propagated";
export type EvidenceLayerKey = "aiDraft" | "humanReviewed" | "finalExport";

export interface EvidenceLayerState {
  aiDraft: boolean;
  humanReviewed: boolean;
  finalExport: boolean;
}

export interface PolygonRegion {
  id: string;
  label: string;
  roi_kind: RoiKind;
  points: number[][];
  stroke: string;
  fill: string;
  source: "ai" | "human";
  ai_confidence?: number;
  human_confidence?: number;
  review_status?: PolygonReviewStatus;
  correction_type?: CorrectionType;
  operator_id?: string;
  timestamp?: string;
  why_detected?: string;
  triggering_features?: string[];
  exportable?: boolean;
  original_polygon_id?: string | null;
  overridden_by_polygon_id?: string | null;
  feedback_domain?: string;
  bed_definition?: string;
  bed_id?: string;
  row_id?: string;
  slot_status?: string;
  propagated_from_polygon_id?: string | null;
}

export interface AiReasoning {
  disease: string;
  spread_risk: string;
  affected_area_percent: number;
  confidence: number;
}

export interface ZoneInsight {
  affected_area_percent: number;
  cluster: string;
  spread_direction: string;
  priority: string;
}

export interface RoiData {
  leaf: string;
  flower: string;
  fruit: string;
  ripeness: string;
}

export interface PromptAuditEntry {
  id: string;
  provider: "local" | "chatgpt";
  prompt: string;
  response: string;
  created_at: string;
}

export interface LeafRoiEvidence {
  roi_id: string;
  bbox_xyxy: number[];
  tight_crop_url: string;
  context_crop_url: string;
  mask_url: string;
  possible_issue: string;
  evidence_summary: string;
  review_recommended: boolean;
  status: string;
  confidence: number;
  morphology_summary: string;
}

export interface LeafEvidence {
  status: string;
  overlay_url: string;
  mask_url: string;
  roi_count: number;
  dino_embedding_count: number;
  feature_summary_url: string;
  patch_summary_url: string;
  triage_summary: string;
  triage_risk: string;
  rois: LeafRoiEvidence[];
}

export interface FruitDetection {
  instance_id: string;
  class_name: string;
  class_id: number;
  confidence: number;
  bbox_xyxy: number[];
  crop_url: string;
  mask_url: string;
  source: string;
}

export interface FruitEvidence {
  status: string;
  overlay_url: string;
  detection_count: number;
  class_counts: Record<string, number>;
  sam_status: string;
  sam_message: string;
  sam_refined_count: number;
  detections: FruitDetection[];
}

export interface RgbEvidence {
  status: string;
  bed_definition?: string;
  bed_detection_policy?: string;
  mulch_only_policy?: string;
  annotated_url: string;
  bed_mask_url: string;
  green_mask_url: string;
  occupancy_heatmap_url?: string;
  vigor_heatmap_url?: string;
  report_summary_url: string;
  farmer_summary: string;
  counts: Record<string, number>;
  beds: any[];
  rows: any[];
  plants: any[];
  expected_positions: any[];
  missing_gaps: any[];
  weak_clusters: any[];
  sparse_zones: any[];
  weed_zones: any[];
  concern_zones: any[];
  temporal_ready?: Record<string, any>;
  notes: string[];
}

export interface ReviewItem {
  id: string;
  filename: string;
  image_url: string;
  image_width: number;
  image_height: number;
  review_status: ReviewStatus;
  ai_reasoning: AiReasoning;
  zone_insight: ZoneInsight;
  roi_data: RoiData;
  ai_polygons: PolygonRegion[];
  human_polygons: PolygonRegion[];
  recommended_action: RecommendedAction;
  human_decision: string;
  human_notes: string;
  confidence_override: ConfidenceOverride;
  export_task_requested: boolean;
  send_to_drone_requested: boolean;
  corrective_prompt: string;
  corrective_input: string;
  prompt_history: PromptAuditEntry[];
  openai_observation?: Record<string, any> | null;
  openai_observation_status: ObservationStatus;
  processing_state: string;
  processing_error: string;
  final_evidence?: Record<string, any> | null;
  location?: {
    latitude: number | null;
    longitude: number | null;
    map_url: string | null;
    source: string;
    available: boolean;
  } | null;
  rgb_evidence?: RgbEvidence | null;
  leaf_evidence?: LeafEvidence | null;
  fruit_evidence?: FruitEvidence | null;
}

export interface ReviewItemSummary {
  id: string;
  filename: string;
  image_url: string;
  review_status: ReviewStatus;
  recommended_action: RecommendedAction;
  ai_confidence: number;
}

export interface BatchProgress {
  total: number;
  reviewed: number;
  needs_attention: number;
  pending: number;
}

export interface ReviewBatch {
  batch_id: string;
  name: string;
  total_items: number;
  current_index: number;
  progress: BatchProgress;
  items: ReviewItemSummary[];
}

export interface ReviewBatchDetail {
  batch: ReviewBatch;
  current_item: ReviewItem;
}

export interface UploadProgressState {
  total: number;
  selected: number;
  uploaded: number;
  label: string;
}
