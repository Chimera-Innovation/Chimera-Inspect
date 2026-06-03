import { create } from "zustand";
import type {
  ActiveRoi,
  ConfidenceOverride,
  CorrectionType,
  EvidenceLayerKey,
  EvidenceLayerState,
  ObservationStatus,
  PolygonRegion,
  PolygonReviewStatus,
  RecommendedAction,
  ReviewBatch,
  ReviewBatchDetail,
  ReviewItem,
  ReviewStatus,
  RoiKind,
  UploadProgressState
} from "../types/review";

type DrawingTool = "polygon" | "paint";
type PaintToolPatch = Partial<{
  paintRoiKind: RoiKind;
  paintLabel: string;
  paintBrushSize: number;
}>;

interface ReviewConsoleState {
  mode: "batch" | "single";
  batch: ReviewBatch | null;
  currentItem: ReviewItem | null;
  activeRoi: ActiveRoi;
  evidenceLayers: EvidenceLayerState;
  selectedPolygonId: string | null;
  drawingMode: boolean;
  drawingTool: DrawingTool;
  draftPolygon: number[][];
  paintRoiKind: RoiKind;
  paintLabel: string;
  paintBrushSize: number;
  loading: boolean;
  saving: boolean;
  dirty: boolean;
  error: string | null;
  uploadProgress: UploadProgressState;
  undoStack: ReviewItem[];
  redoStack: ReviewItem[];
  setMode: (mode: "batch" | "single") => void;
  setBatchDetail: (detail: ReviewBatchDetail) => void;
  setLoading: (loading: boolean) => void;
  setSaving: (saving: boolean) => void;
  setError: (message: string | null) => void;
  setUploadProgress: (progress: Partial<UploadProgressState>) => void;
  replaceCurrentItem: (item: ReviewItem, dirty?: boolean) => void;
  updateCurrentItem: (patch: Partial<ReviewItem>) => void;
  setActiveRoi: (roi: ActiveRoi) => void;
  setEvidenceLayer: (layer: EvidenceLayerKey, visible: boolean) => void;
  selectPolygon: (polygonId: string | null) => void;
  startDrawing: (tool?: DrawingTool) => void;
  cancelDrawing: () => void;
  addDraftPoint: (point: number[]) => void;
  finalizeDraft: () => void;
  saveDraftPolygon: () => ReviewItem | null;
  setPaintTool: (patch: PaintToolPatch) => void;
  updateHumanPolygon: (polygonId: string, points: number[][]) => void;
  updateSelectedPolygon: (patch: Partial<PolygonRegion>) => void;
  setSelectedPolygonStatus: (status: PolygonReviewStatus) => void;
  duplicateSelectedPolygon: () => void;
  softDeleteSelectedPolygon: () => void;
  mergeSelectedWithPrevious: () => void;
  splitSelectedPolygon: () => void;
  propagateSelectedToSimilar: () => number;
  undo: () => void;
  redo: () => void;
  setReviewStatus: (status: ReviewStatus) => void;
  setRecommendedAction: (action: RecommendedAction) => void;
  setConfidenceOverride: (value: ConfidenceOverride) => void;
  setOpenAiObservationStatus: (value: ObservationStatus) => void;
  clearDirty: () => void;
}

const emptyProgress: UploadProgressState = {
  total: 0,
  selected: 0,
  uploaded: 0,
  label: "Awaiting image folder"
};

const defaultLayers: EvidenceLayerState = {
  aiDraft: true,
  humanReviewed: true,
  finalExport: false
};

const roiLabels: Record<RoiKind, string> = {
  bed: "Strawberry planted bed",
  row: "Row centerline",
  plant: "Crown",
  chlorotic: "Chlorotic/small plant",
  expected: "Expected crown slot",
  gap: "Missing gap",
  weak: "Weak plant",
  dead: "Brown/dead crown",
  sparse: "Sparse canopy zone",
  weed: "Weed zone",
  zone: "Priority zone",
  leaf: "Leaf ROI",
  flower: "Flower ROI",
  fruit: "Fruit ROI",
  ripeness: "Ripeness ROI"
};

const paintLabels: Record<RoiKind, string> = {
  ...roiLabels,
  plant: "Strawberry crown",
  chlorotic: "Chlorotic/small plant",
  weed: "Weeds",
  weak: "Weak/small plant",
  dead: "Brown/dead crown",
  sparse: "Sparse canopy",
  bed: "Plant bed",
  zone: "Priority zone",
  gap: "Missing plant"
};

const paintStyles: Record<string, Pick<PolygonRegion, "stroke" | "fill">> = {
  bed: { stroke: "#38bdf8", fill: "rgba(56,189,248,0.18)" },
  row: { stroke: "#eab308", fill: "rgba(234,179,8,0.12)" },
  plant: { stroke: "#22c55e", fill: "rgba(34,197,94,0.18)" },
  chlorotic: { stroke: "#d9f99d", fill: "rgba(217,249,157,0.20)" },
  expected: { stroke: "#60a5fa", fill: "rgba(96,165,250,0.14)" },
  gap: { stroke: "#ef4444", fill: "rgba(239,68,68,0.18)" },
  weak: { stroke: "#f59e0b", fill: "rgba(245,158,11,0.18)" },
  dead: { stroke: "#f97316", fill: "rgba(249,115,22,0.20)" },
  sparse: { stroke: "#f472b6", fill: "rgba(244,114,182,0.18)" },
  weed: { stroke: "#a78bfa", fill: "rgba(167,139,250,0.22)" },
  zone: { stroke: "#fb7185", fill: "rgba(251,113,133,0.18)" },
  leaf: { stroke: "#2dd4bf", fill: "rgba(45,212,191,0.18)" },
  flower: { stroke: "#facc15", fill: "rgba(250,204,21,0.18)" },
  fruit: { stroke: "#22c55e", fill: "rgba(34,197,94,0.18)" },
  ripeness: { stroke: "#f97316", fill: "rgba(249,115,22,0.18)" }
};

function nowIso(): string {
  return new Date().toISOString();
}

function snapshot(item: ReviewItem): ReviewItem {
  return JSON.parse(JSON.stringify(item)) as ReviewItem;
}

function syncBatchItem(batch: ReviewBatch | null, item: ReviewItem | null): ReviewBatch | null {
  if (!batch || !item) {
    return batch;
  }
  const items = batch.items.map((row) =>
    row.id === item.id
      ? {
          ...row,
          review_status: item.review_status,
          recommended_action: item.recommended_action,
          ai_confidence: item.ai_reasoning.confidence
        }
      : row
  );
  const reviewed = items.filter((row) => row.review_status === "reviewed").length;
  const needsAttention = items.filter((row) => row.review_status === "needs_attention").length;
  const pending = items.filter((row) => row.review_status === "pending").length;
  return {
    ...batch,
    items,
    progress: {
      total: items.length,
      reviewed,
      needs_attention: needsAttention,
      pending
    }
  };
}

function humanStyle(status: PolygonReviewStatus, correctionType: CorrectionType): Pick<PolygonRegion, "stroke" | "fill"> {
  if (status === "rejected") {
    return { stroke: "#ef4444", fill: "rgba(239,68,68,0.08)" };
  }
  if (status === "accepted" || correctionType === "human_confirmed") {
    return { stroke: "#22c55e", fill: "rgba(34,197,94,0.14)" };
  }
  if (status === "edited" || correctionType === "geometry_edit" || correctionType === "label_edit") {
    return { stroke: "#2dd4bf", fill: "rgba(45,212,191,0.15)" };
  }
  if (status === "needs_review") {
    return { stroke: "#f59e0b", fill: "rgba(245,158,11,0.13)" };
  }
  return { stroke: "#a78bfa", fill: "rgba(167,139,250,0.17)" };
}

function withHumanReviewMeta(polygon: PolygonRegion, status: PolygonReviewStatus, correctionType: CorrectionType): PolygonRegion {
  const categoryStyle = polygon.source === "human" && status !== "rejected" ? paintStyles[polygon.roi_kind] : null;
  return {
    ...polygon,
    ...(categoryStyle || humanStyle(status, correctionType)),
    review_status: status,
    correction_type: correctionType,
    human_confidence: polygon.human_confidence ?? 1,
    operator_id: polygon.operator_id || "local_operator",
    timestamp: nowIso(),
    exportable: status !== "rejected"
  };
}

function selectedFrom(item: ReviewItem | null, polygonId: string | null): PolygonRegion | null {
  if (!item || !polygonId) {
    return null;
  }
  return [...item.human_polygons, ...item.ai_polygons].find((polygon) => polygon.id === polygonId) || null;
}

function nextHistory(state: ReviewConsoleState): ReviewItem[] {
  return state.currentItem ? [...state.undoStack.slice(-24), snapshot(state.currentItem)] : state.undoStack;
}

function commitItem(state: ReviewConsoleState, nextItem: ReviewItem, selectedPolygonId = state.selectedPolygonId): Partial<ReviewConsoleState> {
  return {
    currentItem: nextItem,
    batch: syncBatchItem(state.batch, nextItem),
    selectedPolygonId,
    undoStack: nextHistory(state),
    redoStack: [],
    dirty: true
  };
}

function draftPolygonItem(state: ReviewConsoleState): { item: ReviewItem; polygonId: string } | null {
  if (!state.currentItem || state.draftPolygon.length < 3) {
    return null;
  }
  const roiKind = state.paintRoiKind || (state.activeRoi === "all" ? "zone" : state.activeRoi);
  const style = paintStyles[roiKind] || paintStyles.zone;
  const label = state.paintLabel.trim() || `${roiLabels[roiKind]} correction`;
  const polygon = withHumanReviewMeta(
    {
      id: `human_${Date.now()}`,
      label,
      roi_kind: roiKind,
      points: state.draftPolygon,
      stroke: style.stroke,
      fill: style.fill,
      source: "human",
      ai_confidence: 0,
      why_detected: `Operator painted this area as ${label} from visible RGB review.`,
      triggering_features: [
        "human-painted evidence",
        `paint label ${label}`,
        `paint category ${roiKind}`,
        `brush size ${state.paintBrushSize}px`
      ],
      original_polygon_id: null
    },
    "manual_added",
    "manual_add"
  );
  return {
    item: {
      ...state.currentItem,
      human_polygons: [...state.currentItem.human_polygons, polygon]
    },
    polygonId: polygon.id
  };
}

function patchPolygon(item: ReviewItem, polygonId: string, patch: Partial<PolygonRegion>): ReviewItem {
  const humanIndex = item.human_polygons.findIndex((polygon) => polygon.id === polygonId);
  if (humanIndex >= 0) {
    const human_polygons = item.human_polygons.map((polygon, index) => {
      if (index !== humanIndex) {
        return polygon;
      }
      const correctionType = patch.correction_type || (patch.roi_kind || patch.label ? "label_edit" : "geometry_edit");
      const status = patch.review_status || (polygon.review_status === "manual_added" ? "manual_added" : "edited");
      return withHumanReviewMeta({ ...polygon, ...patch }, status as PolygonReviewStatus, correctionType as CorrectionType);
    });
    return { ...item, human_polygons };
  }

  const aiIndex = item.ai_polygons.findIndex((polygon) => polygon.id === polygonId);
  if (aiIndex < 0) {
    return item;
  }

  const onlyReviewMetadata = Object.keys(patch).every((key) =>
    ["review_status", "correction_type", "human_confidence", "operator_id", "timestamp", "exportable"].includes(key)
  );

  if (onlyReviewMetadata) {
    const ai_polygons = item.ai_polygons.map((polygon, index) => {
      if (index !== aiIndex) {
        return polygon;
      }
      const status = (patch.review_status || polygon.review_status || "needs_review") as PolygonReviewStatus;
      return {
        ...polygon,
        ...patch,
        review_status: status,
        correction_type: patch.correction_type || (status === "rejected" ? "rejected" : "human_confirmed"),
        operator_id: patch.operator_id || polygon.operator_id || "local_operator",
        timestamp: patch.timestamp || nowIso(),
        exportable: status !== "rejected"
      };
    });
    return { ...item, ai_polygons };
  }

  const source = item.ai_polygons[aiIndex];
  const roiKind = (patch.roi_kind || source.roi_kind) as RoiKind;
  const existingHumanIndex = item.human_polygons.findIndex((polygon) => polygon.original_polygon_id === source.id && polygon.review_status !== "rejected");
  if (existingHumanIndex >= 0) {
    const human_polygons = item.human_polygons.map((polygon, index) => {
      if (index !== existingHumanIndex) {
        return polygon;
      }
      return withHumanReviewMeta(
        {
          ...polygon,
          ...patch,
          label: patch.label || polygon.label,
          roi_kind: roiKind,
          original_polygon_id: source.id
        },
        "edited",
        patch.roi_kind || patch.label ? "label_edit" : "geometry_edit"
      );
    });
    return { ...item, human_polygons };
  }
  const humanDraft = withHumanReviewMeta(
    {
      ...source,
      ...patch,
      id: `human_${Date.now()}`,
      label: patch.label || `${roiLabels[roiKind]} correction`,
      roi_kind: roiKind,
      source: "human",
      original_polygon_id: source.id
    },
    "edited",
    patch.roi_kind || patch.label ? "label_edit" : "geometry_edit"
  );
  return { ...item, human_polygons: [...item.human_polygons, humanDraft] };
}

const crownStructureKinds = new Set<RoiKind>(["plant", "chlorotic", "weak", "dead", "expected", "gap", "sparse"]);

function polygonArea(points: number[][]): number {
  if (points.length < 3) {
    return 0;
  }
  let area = 0;
  for (let index = 0; index < points.length; index += 1) {
    const [x1, y1] = points[index];
    const [x2, y2] = points[(index + 1) % points.length];
    area += x1 * y2 - x2 * y1;
  }
  return Math.abs(area) / 2;
}

function propagationFamily(roiKind: RoiKind): string {
  if (crownStructureKinds.has(roiKind)) {
    return "crown_structure";
  }
  if (roiKind === "weed") {
    return "weed";
  }
  if (roiKind === "bed" || roiKind === "row") {
    return "row_structure";
  }
  if (roiKind === "zone") {
    return "priority_zone";
  }
  return roiKind;
}

function parseFeatureMetrics(polygon: PolygonRegion): Record<string, number> {
  const metrics: Record<string, number> = {};
  for (const feature of polygon.triggering_features || []) {
    const match = String(feature).match(/^([a-z_ ]+?)\s(-?\d+(?:\.\d+)?)$/i);
    if (!match) {
      continue;
    }
    const key = match[1].trim().toLowerCase().replace(/\s+/g, "_");
    metrics[key] = Number(match[2]);
  }
  return metrics;
}

function featureDistance(reference: PolygonRegion, candidate: PolygonRegion): number | null {
  const refMetrics = parseFeatureMetrics(reference);
  const candidateMetrics = parseFeatureMetrics(candidate);
  const sharedKeys = Object.keys(refMetrics).filter((key) => key in candidateMetrics);
  if (sharedKeys.length === 0) {
    return null;
  }
  const deltas = sharedKeys.map((key) => Math.abs(refMetrics[key] - candidateMetrics[key]));
  return deltas.reduce((sum, value) => sum + value, 0) / sharedKeys.length;
}

function sizeDifference(reference: PolygonRegion, candidate: PolygonRegion): number {
  const referenceArea = polygonArea(reference.points);
  const candidateArea = polygonArea(candidate.points);
  if (referenceArea <= 0 || candidateArea <= 0) {
    return 0;
  }
  return Math.abs(referenceArea - candidateArea) / Math.max(referenceArea, candidateArea);
}

function propagationContextMatch(reference: PolygonRegion, candidate: PolygonRegion): boolean {
  if (reference.row_id && candidate.row_id) {
    return reference.row_id === candidate.row_id;
  }
  if (reference.bed_id && candidate.bed_id) {
    return reference.bed_id === candidate.bed_id;
  }
  return false;
}

function sourcePolygonForPropagation(item: ReviewItem, polygon: PolygonRegion): PolygonRegion {
  if (polygon.source === "human" && polygon.original_polygon_id) {
    return item.ai_polygons.find((candidate) => candidate.id === polygon.original_polygon_id) || polygon;
  }
  return polygon;
}

function propagationStatus(selected: PolygonRegion): PolygonReviewStatus {
  if (selected.review_status === "rejected") {
    return "rejected";
  }
  if (selected.source === "human" && selected.review_status && selected.review_status !== "accepted") {
    return "edited";
  }
  return "accepted";
}

function propagationPatch(reference: PolygonRegion, candidate: PolygonRegion, selected: PolygonRegion): PolygonRegion {
  const status = propagationStatus(selected);
  const baseHumanConfidence = selected.human_confidence ?? Math.max(0.7, candidate.ai_confidence || 0.0);
  return withHumanReviewMeta(
    {
      ...candidate,
      id: `human_${Date.now()}_${candidate.id}`,
      label: selected.label || candidate.label,
      roi_kind: selected.roi_kind,
      source: "human",
      human_confidence: baseHumanConfidence,
      original_polygon_id: candidate.id,
      propagated_from_polygon_id: selected.id,
      row_id: candidate.row_id || reference.row_id || "",
      bed_id: candidate.bed_id || reference.bed_id || "",
      slot_status: selected.slot_status || candidate.slot_status || "",
      feedback_domain: selected.feedback_domain || candidate.feedback_domain || "rgb_inspection",
      bed_definition: selected.bed_definition || candidate.bed_definition || "",
      why_detected: `Operator propagated a ${selected.roi_kind} correction across similar evidence in ${candidate.row_id || candidate.bed_id || "this row context"}.`,
      triggering_features: [
        ...(candidate.triggering_features || []),
        `propagated from ${selected.id}`,
      ],
      exportable: status !== "rejected",
    },
    status,
    "propagated"
  );
}

function propagationScore(reference: PolygonRegion, candidate: PolygonRegion): number {
  let score = 0;
  if (propagationFamily(reference.roi_kind) !== propagationFamily(candidate.roi_kind)) {
    return 0;
  }
  score += 1;

  const confidenceDelta = Math.abs((reference.ai_confidence || 0) - (candidate.ai_confidence || 0));
  if (confidenceDelta <= 0.18) {
    score += 1;
  } else if (confidenceDelta <= 0.3) {
    score += 0.5;
  }

  const distance = featureDistance(reference, candidate);
  if (distance === null) {
    score += 0.5;
  } else if (distance <= 0.18) {
    score += 1;
  } else if (distance <= 0.35) {
    score += 0.5;
  }

  const areaDelta = sizeDifference(reference, candidate);
  if (areaDelta <= 0.25) {
    score += 1;
  } else if (areaDelta <= 0.45) {
    score += 0.5;
  }

  return score;
}

function matchingPropagationTargets(item: ReviewItem, polygon: PolygonRegion): PolygonRegion[] {
  const reference = sourcePolygonForPropagation(item, polygon);
  if (!reference.row_id && !reference.bed_id) {
    return [];
  }
  const humanByOriginalId = new Map(
    item.human_polygons
      .filter((candidate) => candidate.original_polygon_id)
      .map((candidate) => [candidate.original_polygon_id as string, candidate])
  );

  return item.ai_polygons.filter((candidate) => {
    if (candidate.id === reference.id || candidate.id === polygon.id) {
      return false;
    }
    const existingHuman = humanByOriginalId.get(candidate.id);
    if (existingHuman && existingHuman.correction_type !== "propagated") {
      return false;
    }
    const status = candidate.review_status || "draft";
    if (!(status === "draft" || status === "needs_review")) {
      return false;
    }
    if (!propagationContextMatch(reference, candidate)) {
      return false;
    }
    return propagationScore(reference, candidate) >= 2.5;
  });
}

export function countPropagatablePolygons(item: ReviewItem | null, polygon: PolygonRegion | null): number {
  if (!item || !polygon) {
    return 0;
  }
  return matchingPropagationTargets(item, polygon).length;
}

export const useReviewStore = create<ReviewConsoleState>((set, get) => ({
  mode: "batch",
  batch: null,
  currentItem: null,
  activeRoi: "plant",
  evidenceLayers: defaultLayers,
  selectedPolygonId: null,
  drawingMode: false,
  drawingTool: "polygon",
  draftPolygon: [],
  paintRoiKind: "plant",
  paintLabel: "Strawberry crown",
  paintBrushSize: 18,
  loading: false,
  saving: false,
  dirty: false,
  error: null,
  uploadProgress: emptyProgress,
  undoStack: [],
  redoStack: [],
  setMode: (mode) => set({ mode }),
  setBatchDetail: (detail) =>
    set({
      batch: detail.batch,
      currentItem: detail.current_item,
      selectedPolygonId: null,
      dirty: false,
      draftPolygon: [],
      drawingMode: false,
      drawingTool: "polygon",
      error: null,
      undoStack: [],
      redoStack: []
    }),
  setLoading: (loading) => set({ loading }),
  setSaving: (saving) => set({ saving }),
  setError: (error) => set({ error }),
  setUploadProgress: (progress) => set((state) => ({ uploadProgress: { ...state.uploadProgress, ...progress } })),
  replaceCurrentItem: (item, dirty = false) =>
    set((state) => ({
      currentItem: item,
      batch: syncBatchItem(state.batch, item),
      selectedPolygonId: selectedFrom(item, state.selectedPolygonId) ? state.selectedPolygonId : null,
      dirty
    })),
  updateCurrentItem: (patch) =>
    set((state) => {
      if (!state.currentItem) {
        return {} as Partial<ReviewConsoleState>;
      }
      const nextItem = { ...state.currentItem, ...patch };
      return { currentItem: nextItem, batch: syncBatchItem(state.batch, nextItem), dirty: true };
    }),
  setActiveRoi: (activeRoi) =>
    set((state) => {
      if (activeRoi !== "all" && paintStyles[activeRoi]) {
        return {
          activeRoi,
          selectedPolygonId: null,
          paintRoiKind: activeRoi,
          paintLabel: paintLabels[activeRoi]
        };
      }
      return { activeRoi, selectedPolygonId: null };
    }),
  setEvidenceLayer: (layer, visible) => set((state) => ({ evidenceLayers: { ...state.evidenceLayers, [layer]: visible } })),
  selectPolygon: (selectedPolygonId) => set({ selectedPolygonId }),
  startDrawing: (drawingTool = "polygon") => set({ drawingMode: true, drawingTool, draftPolygon: [] }),
  cancelDrawing: () => set({ drawingMode: false, draftPolygon: [] }),
  addDraftPoint: (point) => set((state) => ({ draftPolygon: [...state.draftPolygon, point] })),
  setPaintTool: (patch) =>
    set((state) => ({
      ...patch,
      activeRoi: patch.paintRoiKind || state.activeRoi
    })),
  saveDraftPolygon: () => {
    let savedItem: ReviewItem | null = null;
    set((state) => {
      const draft = draftPolygonItem(state);
      if (!draft) {
        return { drawingMode: false, draftPolygon: [] } as Partial<ReviewConsoleState>;
      }
      savedItem = draft.item;
      return {
        ...commitItem(state, draft.item, draft.polygonId),
        drawingMode: false,
        drawingTool: "polygon",
        draftPolygon: []
      };
    });
    return savedItem;
  },
  finalizeDraft: () =>
    set((state) => {
      const draft = draftPolygonItem(state);
      if (!draft) {
        return { drawingMode: false, draftPolygon: [] } as Partial<ReviewConsoleState>;
      }
      return {
        ...commitItem(state, draft.item, draft.polygonId),
        drawingMode: false,
        drawingTool: "polygon",
        draftPolygon: []
      };
    }),
  updateHumanPolygon: (polygonId, points) =>
    set((state) => {
      if (!state.currentItem) {
        return {} as Partial<ReviewConsoleState>;
      }
      const nextItem = patchPolygon(state.currentItem, polygonId, { points, review_status: "edited", correction_type: "geometry_edit" });
      return commitItem(state, nextItem, polygonId);
    }),
  updateSelectedPolygon: (patch) =>
    set((state) => {
      if (!state.currentItem || !state.selectedPolygonId) {
        return {} as Partial<ReviewConsoleState>;
      }
      const before = selectedFrom(state.currentItem, state.selectedPolygonId);
      const nextItem = patchPolygon(state.currentItem, state.selectedPolygonId, patch);
      const relabeledOverride = before?.source === "ai"
        ? nextItem.human_polygons.find((polygon) => polygon.original_polygon_id === before.id && polygon.review_status !== "rejected")
        : null;
      const selectedId = relabeledOverride?.id || (selectedFrom(nextItem, state.selectedPolygonId) ? state.selectedPolygonId : nextItem.human_polygons[nextItem.human_polygons.length - 1]?.id || null);
      return commitItem(state, nextItem, selectedId);
    }),
  setSelectedPolygonStatus: (status) =>
    get().updateSelectedPolygon({
      review_status: status,
      correction_type: status === "rejected" ? "rejected" : "human_confirmed",
      exportable: status !== "rejected"
    }),
  duplicateSelectedPolygon: () =>
    set((state) => {
      const selected = selectedFrom(state.currentItem, state.selectedPolygonId);
      if (!state.currentItem || !selected) {
        return {} as Partial<ReviewConsoleState>;
      }
      const copy = withHumanReviewMeta(
        {
          ...selected,
          id: `human_${Date.now()}`,
          label: `${selected.label} copy`,
          points: selected.points.map((point) => [point[0] + 12, point[1] + 12]),
          source: "human",
          original_polygon_id: selected.source === "ai" ? selected.id : selected.original_polygon_id || selected.id
        },
        "edited",
        "duplicated"
      );
      const nextItem = { ...state.currentItem, human_polygons: [...state.currentItem.human_polygons, copy] };
      return commitItem(state, nextItem, copy.id);
    }),
  softDeleteSelectedPolygon: () => get().setSelectedPolygonStatus("rejected"),
  mergeSelectedWithPrevious: () =>
    set((state) => {
      if (!state.currentItem || !state.selectedPolygonId) {
        return {} as Partial<ReviewConsoleState>;
      }
      const index = state.currentItem.human_polygons.findIndex((polygon) => polygon.id === state.selectedPolygonId);
      if (index <= 0) {
        return {} as Partial<ReviewConsoleState>;
      }
      const current = state.currentItem.human_polygons[index];
      const previous = state.currentItem.human_polygons[index - 1];
      const merged = withHumanReviewMeta(
        {
          ...current,
          id: `human_${Date.now()}`,
          label: `Merged ${current.label}`,
          points: [...previous.points, ...current.points]
        },
        "edited",
        "geometry_edit"
      );
      const human_polygons = state.currentItem.human_polygons
        .map((polygon, rowIndex) =>
          rowIndex === index || rowIndex === index - 1
            ? withHumanReviewMeta({ ...polygon, exportable: false }, "rejected", "rejected")
            : polygon
        )
        .concat(merged);
      const nextItem = { ...state.currentItem, human_polygons };
      return commitItem(state, nextItem, merged.id);
    }),
  splitSelectedPolygon: () =>
    set((state) => {
      const selected = selectedFrom(state.currentItem, state.selectedPolygonId);
      if (!state.currentItem || !selected || selected.source !== "human" || selected.points.length < 6) {
        return {} as Partial<ReviewConsoleState>;
      }
      const midpoint = Math.ceil(selected.points.length / 2);
      const first = withHumanReviewMeta({ ...selected, id: `human_${Date.now()}_a`, label: `${selected.label} A`, points: selected.points.slice(0, midpoint) }, "edited", "geometry_edit");
      const second = withHumanReviewMeta({ ...selected, id: `human_${Date.now()}_b`, label: `${selected.label} B`, points: selected.points.slice(midpoint) }, "edited", "geometry_edit");
      const human_polygons = state.currentItem.human_polygons
        .map((polygon) => (polygon.id === selected.id ? withHumanReviewMeta({ ...polygon, exportable: false }, "rejected", "rejected") : polygon))
        .concat([first, second]);
      const nextItem = { ...state.currentItem, human_polygons };
      return commitItem(state, nextItem, first.id);
    }),
  propagateSelectedToSimilar: () => {
    let propagatedCount = 0;
    set((state) => {
      const selected = selectedFrom(state.currentItem, state.selectedPolygonId);
      if (!state.currentItem || !selected) {
        return {} as Partial<ReviewConsoleState>;
      }

      const targets = matchingPropagationTargets(state.currentItem, selected);
      if (!targets.length) {
        return {} as Partial<ReviewConsoleState>;
      }
      propagatedCount = targets.length;

      const reference = sourcePolygonForPropagation(state.currentItem, selected);
      const targetMap = new Map(targets.map((polygon) => [polygon.id, propagationPatch(reference, polygon, selected)]));

      const updatedHumanPolygons = state.currentItem.human_polygons.map((polygon) => {
        const originalId = polygon.original_polygon_id || "";
        if (!originalId || !targetMap.has(originalId)) {
          return polygon;
        }
        const propagated = targetMap.get(originalId) as PolygonRegion;
        targetMap.delete(originalId);
        return {
          ...propagated,
          id: polygon.id,
          original_polygon_id: polygon.original_polygon_id || propagated.original_polygon_id,
        };
      });

      const appendedPolygons = [...targetMap.values()];
      const nextItem = {
        ...state.currentItem,
        human_polygons: [...updatedHumanPolygons, ...appendedPolygons],
      };
      return commitItem(state, nextItem, state.selectedPolygonId);
    });
    return propagatedCount;
  },
  undo: () =>
    set((state) => {
      if (!state.currentItem || state.undoStack.length === 0) {
        return {} as Partial<ReviewConsoleState>;
      }
      const previous = state.undoStack[state.undoStack.length - 1];
      return {
        currentItem: previous,
        batch: syncBatchItem(state.batch, previous),
        undoStack: state.undoStack.slice(0, -1),
        redoStack: [...state.redoStack, snapshot(state.currentItem)],
        selectedPolygonId: null,
        dirty: true
      };
    }),
  redo: () =>
    set((state) => {
      if (!state.currentItem || state.redoStack.length === 0) {
        return {} as Partial<ReviewConsoleState>;
      }
      const nextItem = state.redoStack[state.redoStack.length - 1];
      return {
        currentItem: nextItem,
        batch: syncBatchItem(state.batch, nextItem),
        undoStack: [...state.undoStack, snapshot(state.currentItem)],
        redoStack: state.redoStack.slice(0, -1),
        selectedPolygonId: null,
        dirty: true
      };
    }),
  setReviewStatus: (status) => get().updateCurrentItem({ review_status: status }),
  setRecommendedAction: (recommended_action) => get().updateCurrentItem({ recommended_action }),
  setConfidenceOverride: (confidence_override) => get().updateCurrentItem({ confidence_override }),
  setOpenAiObservationStatus: (openai_observation_status) => get().updateCurrentItem({ openai_observation_status }),
  clearDirty: () => set({ dirty: false, undoStack: [], redoStack: [] })
}));
