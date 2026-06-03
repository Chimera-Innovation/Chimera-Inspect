import React from "react";
import { Circle, Image as KonvaImage, Layer, Line, Rect, Stage } from "react-konva";
import type { ActiveRoi, EvidenceLayerState, PolygonRegion, ReviewItem } from "../types/review";
import ZoneInsightCard from "./ZoneInsightCard";

interface ImageReviewCanvasProps {
  item: ReviewItem | null;
  activeRoi: ActiveRoi;
  evidenceLayers: EvidenceLayerState;
  selectedPolygonId: string | null;
  drawingMode: boolean;
  drawingTool: "polygon" | "paint";
  draftPolygon: number[][];
  paintBrushSize: number;
  loadingMessage?: string | null;
  onAddDraftPoint: (point: number[]) => void;
  onUpdateHumanPolygon: (polygonId: string, points: number[][]) => void;
  onSelectPolygon: (polygonId: string | null) => void;
}

function flatten(points: number[][], scale: number): number[] {
  return points.flatMap((point) => [point[0] * scale, point[1] * scale]);
}

function scaledBBox(polygon: PolygonRegion, scale: number): { x: number; y: number; width: number; height: number } | null {
  const bbox = polygonBBox(polygon);
  if (!bbox) {
    return null;
  }
  const padding = Math.max(6, 12 * scale);
  return {
    x: bbox[0] * scale - padding,
    y: bbox[1] * scale - padding,
    width: Math.max(12, (bbox[2] - bbox[0]) * scale + padding * 2),
    height: Math.max(12, (bbox[3] - bbox[1]) * scale + padding * 2)
  };
}

function filterPolygons(polygons: PolygonRegion[], activeRoi: ActiveRoi): PolygonRegion[] {
  if (activeRoi === "all") {
    return polygons;
  }
  return polygons.filter((polygon) => polygon.roi_kind === activeRoi);
}

function isRejected(polygon: PolygonRegion): boolean {
  return polygon.review_status === "rejected" || polygon.exportable === false;
}

function polygonBBox(polygon: PolygonRegion): [number, number, number, number] | null {
  if (!Array.isArray(polygon.points) || polygon.points.length < 3) {
    return null;
  }
  const xs = polygon.points.map((point) => Number(point[0])).filter(Number.isFinite);
  const ys = polygon.points.map((point) => Number(point[1])).filter(Number.isFinite);
  if (xs.length === 0 || ys.length === 0) {
    return null;
  }
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function bboxArea(bbox: [number, number, number, number]): number {
  return Math.max(0, bbox[2] - bbox[0]) * Math.max(0, bbox[3] - bbox[1]);
}

function bboxIntersection(first: [number, number, number, number], second: [number, number, number, number]): number {
  const width = Math.max(0, Math.min(first[2], second[2]) - Math.max(first[0], second[0]));
  const height = Math.max(0, Math.min(first[3], second[3]) - Math.max(first[1], second[1]));
  return width * height;
}

function humanOverridesAi(human: PolygonRegion, ai: PolygonRegion): boolean {
  if (isRejected(human)) {
    return false;
  }
  if (human.original_polygon_id && human.original_polygon_id === ai.id) {
    return true;
  }
  if (ai.overridden_by_polygon_id && ai.overridden_by_polygon_id === human.id) {
    return true;
  }
  const humanBox = polygonBBox(human);
  const aiBox = polygonBBox(ai);
  if (!humanBox || !aiBox) {
    return false;
  }
  const intersection = bboxIntersection(humanBox, aiBox);
  const aiArea = bboxArea(aiBox);
  const humanArea = bboxArea(humanBox);
  if (intersection <= 0 || aiArea <= 0 || humanArea <= 0) {
    return false;
  }
  return intersection / aiArea >= 0.35 || intersection / Math.min(aiArea, humanArea) >= 0.45;
}

function isOverriddenAiPolygon(ai: PolygonRegion, humanPolygons: PolygonRegion[]): boolean {
  return Boolean(ai.overridden_by_polygon_id) || humanPolygons.some((human) => humanOverridesAi(human, ai));
}

function finalPolygons(item: ReviewItem, activeRoi: ActiveRoi): PolygonRegion[] {
  const human = filterPolygons(item.human_polygons, activeRoi).filter((polygon) => !isRejected(polygon));
  if (human.length > 0) {
    return human;
  }
  return filterPolygons(item.ai_polygons, activeRoi).filter((polygon) => polygon.review_status === "accepted" && !isRejected(polygon));
}

function aiStroke(polygon: PolygonRegion, index: number): string {
  if (isRejected(polygon)) {
    return "#ef4444";
  }
  return index % 2 === 0 ? "#38bdf8" : "#facc15";
}

function aiFill(polygon: PolygonRegion, selected: boolean): string {
  if (isRejected(polygon)) {
    return "rgba(239,68,68,0.02)";
  }
  if (selected) {
    return "rgba(56,189,248,0.06)";
  }
  return "rgba(255,255,255,0.01)";
}

function humanStroke(polygon: PolygonRegion): string {
  if (isRejected(polygon)) {
    return "#ef4444";
  }
  return polygon.stroke;
}

function humanFill(polygon: PolygonRegion): string {
  if (isRejected(polygon)) {
    return "rgba(239,68,68,0.06)";
  }
  return polygon.fill;
}

function displayImageUrl(item: ReviewItem, activeRoi: ActiveRoi): string {
  if (activeRoi === "sparse") {
    return item.rgb_evidence?.occupancy_heatmap_url || item.rgb_evidence?.annotated_url || item.image_url;
  }
  if (activeRoi === "weak" || activeRoi === "dead") {
    return item.rgb_evidence?.vigor_heatmap_url || item.rgb_evidence?.annotated_url || item.image_url;
  }
  if (["bed", "row", "plant", "chlorotic", "expected", "gap", "weak", "dead", "weed", "zone"].includes(activeRoi)) {
    return item.image_url;
  }
  if (activeRoi === "leaf") {
    return item.leaf_evidence?.overlay_url || item.image_url;
  }
  if (activeRoi === "fruit" || activeRoi === "flower" || activeRoi === "ripeness") {
    return item.fruit_evidence?.overlay_url || item.image_url;
  }
  return item.image_url;
}

function displayLayerLabel(item: ReviewItem, activeRoi: ActiveRoi): string {
  if (activeRoi === "bed") {
    return "Strawberry planted-bed view";
  }
  if (activeRoi === "row") {
    return "Inferred strawberry row centerline view";
  }
  if (activeRoi === "plant") {
    return "Strawberry crown detection view";
  }
  if (activeRoi === "chlorotic") {
    return "Chlorotic or visibly small plant view";
  }
  if (activeRoi === "expected") {
    return "Expected crown spacing view";
  }
  if (activeRoi === "gap") {
    return "Missing plant gap view";
  }
  if (activeRoi === "weak") {
    return item.rgb_evidence?.vigor_heatmap_url ? "Row-relative crown vigor heatmap view" : "Weak/small plant comparison view";
  }
  if (activeRoi === "dead") {
    return item.rgb_evidence?.vigor_heatmap_url ? "Row-constrained brown/dead crown candidate view" : "Brown/dead crown candidate view";
  }
  if (activeRoi === "sparse") {
    return item.rgb_evidence?.occupancy_heatmap_url ? "Occupancy heatmap + sparse canopy view" : "Sparse canopy occupancy view";
  }
  if (activeRoi === "weed") {
    return "Weed pressure view";
  }
  if (activeRoi === "zone") {
    return "Priority inspection zone view";
  }
  if (activeRoi === "leaf") {
    return item.leaf_evidence?.overlay_url ? "Leaf segmentation + DINO view" : "Leaf ROI view";
  }
  if (activeRoi === "fruit") {
    return item.fruit_evidence?.sam_refined_count ? "Fruit YOLO + SAM view" : "Fruit YOLO view";
  }
  if (activeRoi === "flower") {
    return item.fruit_evidence?.sam_refined_count ? "Flower YOLO + SAM view" : "Flower YOLO view";
  }
  if (activeRoi === "ripeness") {
    return item.fruit_evidence?.sam_refined_count ? "Ripeness YOLO + SAM view" : "Ripeness YOLO view";
  }
  return item.rgb_evidence?.status === "complete" ? "RGB inspection evidence" : "Source RGB";
}

function rowStructureSummary(item: ReviewItem, activeRoi: ActiveRoi): string[] {
  if (!["weak", "dead", "sparse"].includes(activeRoi)) {
    return [];
  }
  const rows = Array.isArray(item.rgb_evidence?.rows) ? item.rgb_evidence?.rows : [];
  const weakClusters = Array.isArray(item.rgb_evidence?.weak_clusters) ? item.rgb_evidence?.weak_clusters : [];
  const clusterRows = new Set(weakClusters.map((cluster: any) => String(cluster?.row_id || "")).filter(Boolean));
  const selectedRows = rows
    .filter((row: any) => {
      if (activeRoi === "weak" || activeRoi === "dead") {
        return clusterRows.has(String(row?.row_id || "")) || Number(row?.weak_slot_count || 0) > 0;
      }
      return Number(row?.sparse_zone_count || 0) > 0;
    })
    .slice(0, 3);
  return selectedRows.map((row: any) => {
    const rowId = String(row?.row_id || "row");
    const summary = String(row?.summary || "Row structure pending review.");
    const vigor = Number(row?.row_vigor_baseline || 0).toFixed(2);
    const occupancy = Number(row?.occupancy_density || 0).toFixed(2);
    const confidence = Math.round(Number(row?.row_confidence || row?.row_consistency_score || 0) * 100);
    const continuity = Math.round(Number(row?.row_continuity_score || 0) * 100);
    return `${rowId}: ${summary} Vigor ${vigor}, occupancy ${occupancy}, row confidence ${confidence}%, continuity ${continuity}%.`;
  });
}

export default function ImageReviewCanvas({
  item,
  activeRoi,
  evidenceLayers,
  selectedPolygonId,
  drawingMode,
  drawingTool,
  draftPolygon,
  paintBrushSize,
  loadingMessage,
  onAddDraftPoint,
  onUpdateHumanPolygon,
  onSelectPolygon
}: ImageReviewCanvasProps) {
  const wrapperRef = React.useRef<HTMLDivElement | null>(null);
  const paintingRef = React.useRef(false);
  const lastPaintPointRef = React.useRef<number[] | null>(null);
  const [containerWidth, setContainerWidth] = React.useState(960);
  const [image, setImage] = React.useState<HTMLImageElement | null>(null);

  React.useEffect(() => {
    if (!wrapperRef.current || typeof ResizeObserver === "undefined") {
      return;
    }
    const observer = new ResizeObserver((entries) => {
      const nextWidth = entries[0]?.contentRect.width || 960;
      setContainerWidth(Math.max(320, nextWidth));
    });
    observer.observe(wrapperRef.current);
    return () => observer.disconnect();
  }, []);

  React.useEffect(() => {
    if (!item?.image_url) {
      setImage(null);
      return;
    }
    const nextImage = new window.Image();
    nextImage.src = displayImageUrl(item, activeRoi);
    nextImage.onload = () => setImage(nextImage);
    nextImage.onerror = () => setImage(null);
  }, [activeRoi, item]);

  if (!item) {
    return (
      <div className="rounded-3xl border border-console-border bg-console-panel p-6 shadow-console">
        <div className="flex h-[620px] items-center justify-center rounded-2xl border border-dashed border-console-border bg-console-panelAlt px-6 text-center text-console-muted">
          {loadingMessage || "Load a batch to begin operator review."}
        </div>
      </div>
    );
  }

  if (item.processing_state === "failed") {
    return (
      <div className="rounded-3xl border border-console-border bg-console-panel p-6 shadow-console">
        <div className="flex h-[620px] items-center justify-center rounded-2xl border border-rose-500/40 bg-rose-500/10 px-6 text-center text-rose-100">
          {item.processing_error || "Processing failed for this image."}
        </div>
      </div>
    );
  }

  const baseWidth = image?.naturalWidth || item.image_width;
  const baseHeight = image?.naturalHeight || item.image_height;
  const scale = Math.min(containerWidth / baseWidth, 1);
  const stageWidth = baseWidth * scale;
  const stageHeight = baseHeight * scale;
  const humanPolygons = evidenceLayers.humanReviewed ? filterPolygons(item.human_polygons, activeRoi) : [];
  const overridePolygons = item.human_polygons.filter((polygon) => !isRejected(polygon));
  const aiPolygons = evidenceLayers.aiDraft
    ? filterPolygons(item.ai_polygons, activeRoi).filter((polygon) => !isOverriddenAiPolygon(polygon, overridePolygons))
    : [];
  const exportPolygons = evidenceLayers.finalExport ? finalPolygons(item, activeRoi) : [];
  const draftPointsFlat = flatten(draftPolygon, scale);
  const layerLabel = displayLayerLabel(item, activeRoi);
  const rowSummaries = rowStructureSummary(item, activeRoi);
  function addPaintPoint(stage: any) {
    const pointer = stage?.getPointerPosition();
    if (!pointer || scale <= 0) {
      return;
    }
    const point = [pointer.x / scale, pointer.y / scale];
    const last = lastPaintPointRef.current;
    if (last) {
      const dx = point[0] - last[0];
      const dy = point[1] - last[1];
      if (Math.sqrt(dx * dx + dy * dy) < Math.max(2, paintBrushSize * 0.25)) {
        return;
      }
    }
    lastPaintPointRef.current = point;
    onAddDraftPoint(point);
  }

  return (
    <div className="rounded-3xl border border-console-border bg-console-panel p-4 shadow-console">
      <div className="mb-3 flex items-center justify-between gap-4">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-console-muted">Source RGB</div>
          <div className="text-sm text-slate-300">{layerLabel}. Bed means plant-occupied crown/canopy row, not bare mulch.</div>
        </div>
        <div className="flex items-center gap-2">
          <div className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-xs text-console-muted">{activeRoi === "all" ? "All ROI" : activeRoi}</div>
          <div className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-xs text-console-muted">{item.filename}</div>
        </div>
      </div>
      <div className="mb-3 grid gap-3 lg:grid-cols-[16rem,minmax(0,1fr)]">
        <ZoneInsightCard zoneInsight={item.zone_insight} />
        {rowSummaries.length > 0 ? (
          <div className="rounded-2xl border border-console-border bg-console-panelAlt p-3 text-xs text-slate-200">
            <div className="mb-2 uppercase tracking-[0.22em] text-console-accent">Row Structure</div>
            <div className="grid gap-1 md:grid-cols-3">
              {rowSummaries.map((summary) => (
                <div key={summary} className="rounded-xl bg-slate-950/35 px-2 py-2">{summary}</div>
              ))}
            </div>
          </div>
        ) : null}
      </div>
      <div ref={wrapperRef} className="relative overflow-auto rounded-2xl border border-console-border bg-slate-950/80 p-3">
        <div className="relative inline-block">
          <Stage
            width={stageWidth}
            height={stageHeight}
            onMouseDown={(event) => {
              if (!drawingMode || drawingTool !== "paint") {
                return;
              }
              paintingRef.current = true;
              addPaintPoint(event.target.getStage());
            }}
            onMouseMove={(event) => {
              if (!drawingMode || drawingTool !== "paint" || !paintingRef.current) {
                return;
              }
              addPaintPoint(event.target.getStage());
            }}
            onMouseUp={() => {
              paintingRef.current = false;
              lastPaintPointRef.current = null;
            }}
            onMouseLeave={() => {
              paintingRef.current = false;
              lastPaintPointRef.current = null;
            }}
            onClick={(event) => {
              if (drawingMode && drawingTool === "paint") {
                return;
              }
              if (!drawingMode && event.target === event.target.getStage()) {
                onSelectPolygon(null);
                return;
              }
              if (!drawingMode) {
                return;
              }
              const pointer = event.target.getStage()?.getPointerPosition();
              if (!pointer) {
                return;
              }
              onAddDraftPoint([pointer.x / scale, pointer.y / scale]);
            }}
          >
            <Layer>
              {image ? <KonvaImage image={image} width={stageWidth} height={stageHeight} listening={false} /> : null}
              {aiPolygons.map((polygon, index) => (
                <React.Fragment key={polygon.id}>
                  {scaledBBox(polygon, scale) ? (
                    <Rect
                      {...scaledBBox(polygon, scale)!}
                      fill="rgba(255,255,255,0.01)"
                      listening={!drawingMode}
                      onClick={(event) => {
                        event.cancelBubble = true;
                        onSelectPolygon(polygon.id);
                      }}
                      onTap={(event) => {
                        event.cancelBubble = true;
                        onSelectPolygon(polygon.id);
                      }}
                      onMouseEnter={(event) => {
                        const container = event.target.getStage()?.container();
                        if (container && !drawingMode) {
                          container.style.cursor = "pointer";
                        }
                      }}
                      onMouseLeave={(event) => {
                        const container = event.target.getStage()?.container();
                        if (container) {
                          container.style.cursor = "default";
                        }
                      }}
                    />
                  ) : null}
                  <Line
                    points={flatten(polygon.points, scale)}
                    closed
                    stroke={aiStroke(polygon, index)}
                    strokeWidth={selectedPolygonId === polygon.id ? 4 : 2}
                    fill={aiFill(polygon, selectedPolygonId === polygon.id)}
                    dash={[10, 6]}
                    opacity={isRejected(polygon) ? 0.28 : 0.95}
                    shadowColor={selectedPolygonId === polygon.id ? "#e0f2fe" : undefined}
                    shadowBlur={selectedPolygonId === polygon.id ? 8 : 0}
                    listening={!drawingMode}
                    hitStrokeWidth={36}
                    onClick={(event) => {
                      event.cancelBubble = true;
                      onSelectPolygon(polygon.id);
                    }}
                    onTap={(event) => {
                      event.cancelBubble = true;
                      onSelectPolygon(polygon.id);
                    }}
                    onMouseEnter={(event) => {
                      const container = event.target.getStage()?.container();
                      if (container && !drawingMode) {
                        container.style.cursor = "pointer";
                      }
                    }}
                    onMouseLeave={(event) => {
                      const container = event.target.getStage()?.container();
                      if (container) {
                        container.style.cursor = "default";
                      }
                    }}
                  />
                </React.Fragment>
              ))}
              {humanPolygons.map((polygon) => (
                <React.Fragment key={polygon.id}>
                  <Line
                    points={flatten(polygon.points, scale)}
                    closed
                    stroke={humanStroke(polygon)}
                    strokeWidth={selectedPolygonId === polygon.id ? 5 : 3}
                    fill={humanFill(polygon)}
                    opacity={isRejected(polygon) ? 0.34 : 0.95}
                    shadowColor={selectedPolygonId === polygon.id ? "#ccfbf1" : undefined}
                    shadowBlur={selectedPolygonId === polygon.id ? 10 : 0}
                    listening={!drawingMode}
                    hitStrokeWidth={28}
                    onClick={(event) => {
                      event.cancelBubble = true;
                      onSelectPolygon(polygon.id);
                    }}
                    onTap={(event) => {
                      event.cancelBubble = true;
                      onSelectPolygon(polygon.id);
                    }}
                    onMouseEnter={(event) => {
                      const container = event.target.getStage()?.container();
                      if (container && !drawingMode) {
                        container.style.cursor = "pointer";
                      }
                    }}
                    onMouseLeave={(event) => {
                      const container = event.target.getStage()?.container();
                      if (container) {
                        container.style.cursor = "default";
                      }
                    }}
                  />
                  {selectedPolygonId === polygon.id && !isRejected(polygon) ? polygon.points.map((point, index) => (
                    <Circle
                      key={`${polygon.id}-${index}`}
                      x={point[0] * scale}
                      y={point[1] * scale}
                      radius={6}
                      fill="#f8fafc"
                      stroke={polygon.stroke}
                      strokeWidth={2}
                      draggable
                      onDragMove={(event) => {
                        const nextPoints = polygon.points.map((entry) => [...entry]);
                        nextPoints[index] = [event.target.x() / scale, event.target.y() / scale];
                        onUpdateHumanPolygon(polygon.id, nextPoints);
                      }}
                    />
                  )) : null}
                </React.Fragment>
              ))}
              {exportPolygons.map((polygon) => (
                <Line
                  key={`final-${polygon.id}`}
                  points={flatten(polygon.points, scale)}
                  closed
                  stroke="#4ade80"
                  strokeWidth={5}
                  fill="rgba(74,222,128,0.06)"
                  dash={[2, 4]}
                  listening={false}
                />
              ))}
              {draftPolygon.length > 0 ? (
                <Line
                  points={draftPointsFlat}
                  stroke={drawingTool === "paint" ? "#a78bfa" : "#f97316"}
                  strokeWidth={drawingTool === "paint" ? Math.max(2, paintBrushSize * scale) : 3}
                  lineCap="round"
                  lineJoin="round"
                  closed={drawingTool !== "paint" && draftPolygon.length >= 3}
                  fill={drawingTool === "paint" ? "rgba(167,139,250,0.18)" : "rgba(249,115,22,0.08)"}
                  dash={drawingTool === "paint" ? undefined : [6, 4]}
                  opacity={0.9}
                />
              ) : null}
            </Layer>
          </Stage>
        </div>
      </div>
    </div>
  );
}
