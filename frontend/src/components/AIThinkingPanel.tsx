import React from "react";
import type { ActiveRoi, FruitDetection, ObservationStatus, ReviewItem } from "../types/review";

interface AIThinkingPanelProps {
  item?: ReviewItem | null;
  activeRoi: ActiveRoi;
  onObservationStatusChange?: (value: ObservationStatus) => void;
}

function formatTime(value: string): string {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleTimeString();
}

function classSummary(detections: FruitDetection[], filter: (row: FruitDetection) => boolean): string {
  const counts = detections.filter(filter).reduce<Record<string, number>>((acc, row) => {
    acc[row.class_name] = (acc[row.class_name] || 0) + 1;
    return acc;
  }, {});
  const parts = Object.entries(counts).map(([label, count]) => `${label}: ${count}`);
  return parts.length > 0 ? parts.join(", ") : "No detections in this layer.";
}

function renderObservationList(value: unknown): string {
  if (Array.isArray(value)) {
    if (!value.length) {
      return "None noted.";
    }
    return value
      .map((entry) => {
        if (typeof entry === "string") {
          return entry;
        }
        if (entry && typeof entry === "object") {
          const row = entry as Record<string, any>;
          return row.location_description || row.reason_for_flag || row.visible_condition || row.reason || JSON.stringify(row);
        }
        return String(entry);
      })
      .join("; ");
  }
  return typeof value === "string" && value ? value : "None noted.";
}

export default function AIThinkingPanel({ item, activeRoi, onObservationStatusChange }: AIThinkingPanelProps) {
  const reasoning = item?.ai_reasoning;
  const history = item?.prompt_history || [];
  const fruitEvidence = item?.fruit_evidence;
  const leafEvidence = item?.leaf_evidence;
  const rgbEvidence = item?.rgb_evidence;
  const rgbCounts = rgbEvidence?.counts || {};
  const showRgbLayer = ["all", "bed", "row", "plant", "expected", "gap", "weak", "dead", "sparse", "weed", "zone"].includes(activeRoi);
  const rowSummaries = Array.isArray(rgbEvidence?.rows)
    ? rgbEvidence?.rows
        .map((row: any) => String(row?.summary || "").trim())
        .filter((value: string) => value.length > 0)
        .slice(0, 3)
    : [];
  const weakClusterSummaries = Array.isArray(rgbEvidence?.weak_clusters)
    ? rgbEvidence?.weak_clusters
        .map((cluster: any) => String(cluster?.location_description || cluster?.reason || "").trim())
        .filter((value: string) => value.length > 0)
        .slice(0, 3)
    : [];
  const rowConfidenceSummaries = Array.isArray(rgbEvidence?.rows)
    ? rgbEvidence.rows
        .map((row: any) => {
          const rowId = row?.row_id || "row";
          const confidence = Math.round(Number(row?.row_confidence || row?.row_consistency_score || 0) * 100);
          const continuity = Math.round(Number(row?.row_continuity_score || 0) * 100);
          const spacing = Math.round(Number(row?.row_spacing_confidence || 0) * 100);
          return `${rowId}: confidence ${confidence}%, continuity ${continuity}%, spacing ${spacing}%`;
        })
        .slice(0, 4)
    : [];
  const temporalStatus = rgbEvidence?.temporal_ready?.status || "";
  const openaiObservation = item?.openai_observation || null;

  return (
    <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
      <div className="mb-4 text-xs uppercase tracking-[0.24em] text-console-muted">AI Thinking</div>
      {reasoning ? (
        <div className="space-y-2 text-sm text-console-muted">
          <div><span className="text-slate-100">Visible issue:</span> {reasoning.disease}</div>
          <div><span className="text-slate-100">Spread risk:</span> {reasoning.spread_risk}</div>
          <div><span className="text-slate-100">Affected area:</span> {reasoning.affected_area_percent}%</div>
          <div><span className="text-slate-100">Confidence:</span> {(reasoning.confidence * 100).toFixed(0)}%</div>
        </div>
      ) : (
        <div className="text-sm text-console-muted">Load or upload a batch to see reasoning.</div>
      )}

      {item ? (
        <div className="mt-5 border-t border-console-border pt-4 text-sm text-console-muted">
          <div className="mb-2 text-xs uppercase tracking-[0.24em] text-console-muted">Current evidence layer</div>
          {showRgbLayer ? (
            <div className="space-y-2 rounded-xl border border-console-border bg-console-panelAlt p-3">
              <div><span className="text-slate-100">RGB inspection:</span> {rgbEvidence?.status || "pending"}</div>
              <div><span className="text-slate-100">Beds / rows / crowns:</span> {rgbCounts.beds || 0} bed(s), {rgbCounts.rows || 0} row model(s), {rgbCounts.plants || 0} crown(s)</div>
              <div><span className="text-slate-100">Expected / gaps:</span> {rgbCounts.expected_positions || 0} expected slot(s), {rgbCounts.missing_gaps || 0} missing gap(s)</div>
              <div><span className="text-slate-100">Weak / sparse:</span> {rgbCounts.weak_plants || 0} weak marker(s), {rgbCounts.sparse_zones || 0} sparse zone(s)</div>
              <div><span className="text-slate-100">Weak clusters:</span> {rgbCounts.weak_clusters || weakClusterSummaries.length || 0}</div>
              <div><span className="text-slate-100">Brown/dead / weeds:</span> {rgbCounts.brown_dead_crowns || 0} brown/dead marker(s), {rgbCounts.weed_zones || 0} weed zone(s)</div>
              <div><span className="text-slate-100">Priority zones:</span> {rgbCounts.concern_zones || 0}</div>
              {rowConfidenceSummaries.length ? (
                <div>
                  <span className="text-slate-100">Row stability:</span>
                  <div className="mt-1 space-y-1">
                    {rowConfidenceSummaries.map((summary) => (
                      <div key={summary}>- {summary}</div>
                    ))}
                  </div>
                </div>
              ) : null}
              {temporalStatus ? (
                <div><span className="text-slate-100">Temporal readiness:</span> {temporalStatus}</div>
              ) : null}
              {weakClusterSummaries.length ? (
                <div>
                  <span className="text-slate-100">Vigor cluster summaries:</span>
                  <div className="mt-1 space-y-1">
                    {weakClusterSummaries.map((summary) => (
                      <div key={summary}>- {summary}</div>
                    ))}
                  </div>
                </div>
              ) : null}
              {rowSummaries.length ? (
                <div>
                  <span className="text-slate-100">Row summaries:</span>
                  <div className="mt-1 space-y-1">
                    {rowSummaries.map((summary) => (
                      <div key={summary}>- {summary}</div>
                    ))}
                  </div>
                </div>
              ) : null}
              <div className="whitespace-pre-wrap"><span className="text-slate-100">Farmer summary:</span> {rgbEvidence?.farmer_summary || "No RGB summary yet."}</div>
            </div>
          ) : null}
          {activeRoi === "leaf" ? (
            <div className="space-y-2 rounded-xl border border-console-border bg-console-panelAlt p-3">
              <div><span className="text-slate-100">Leaf pipeline:</span> {leafEvidence?.status || "pending"}</div>
              <div><span className="text-slate-100">Leaf ROI count:</span> {leafEvidence?.roi_count || 0}</div>
              <div><span className="text-slate-100">DINO embeddings:</span> {leafEvidence?.dino_embedding_count || 0}</div>
              <div><span className="text-slate-100">Local triage:</span> {leafEvidence?.triage_summary || "No local triage summary yet."}</div>
            </div>
          ) : null}
          {activeRoi === "fruit" ? (
            <div className="space-y-2 rounded-xl border border-console-border bg-console-panelAlt p-3">
              <div><span className="text-slate-100">Fruit pipeline:</span> {fruitEvidence?.status || "pending"}</div>
              <div><span className="text-slate-100">YOLO + SAM:</span> {fruitEvidence?.sam_status === "complete" ? `SAM refined ${fruitEvidence?.sam_refined_count || 0}` : fruitEvidence?.sam_message || fruitEvidence?.sam_status || "pending"}</div>
              <div><span className="text-slate-100">Fruit detections:</span> {classSummary(fruitEvidence?.detections || [], (row) => row.class_name !== "flower")}</div>
            </div>
          ) : null}
          {activeRoi === "flower" ? (
            <div className="space-y-2 rounded-xl border border-console-border bg-console-panelAlt p-3">
              <div><span className="text-slate-100">Flower detections:</span> {classSummary(fruitEvidence?.detections || [], (row) => row.class_name === "flower")}</div>
              <div><span className="text-slate-100">SAM status:</span> {fruitEvidence?.sam_status || "pending"}</div>
            </div>
          ) : null}
          {activeRoi === "ripeness" ? (
            <div className="space-y-2 rounded-xl border border-console-border bg-console-panelAlt p-3">
              <div><span className="text-slate-100">Ripeness classes:</span> {classSummary(fruitEvidence?.detections || [], (row) => ["ripe_fruit", "unripe_fruit", "small_green", "large_green"].includes(row.class_name))}</div>
              <div><span className="text-slate-100">SAM status:</span> {fruitEvidence?.sam_status || "pending"}</div>
            </div>
          ) : null}
        </div>
      ) : null}

      {openaiObservation ? (
        <div className="mt-5 border-t border-console-border pt-4 text-sm text-console-muted">
          <div className="mb-2 flex items-center justify-between gap-3">
            <div className="text-xs uppercase tracking-[0.24em] text-console-muted">OpenAI visual observation</div>
            <div className="rounded-lg border border-console-border bg-console-panelAlt px-2 py-1 text-xs text-slate-300">{item?.openai_observation_status || "pending"}</div>
          </div>
          <div className="space-y-2 rounded-xl border border-console-border bg-console-panelAlt p-3">
            <div><span className="text-slate-100">Visual summary:</span> {openaiObservation.visual_summary || openaiObservation.visible_field_structure || "No summary returned."}</div>
            <div><span className="text-slate-100">Bed observations:</span> {renderObservationList(openaiObservation.bed_observations || openaiObservation.bed_locations)}</div>
            <div><span className="text-slate-100">Plant observations:</span> {renderObservationList(openaiObservation.plant_observations || openaiObservation.visible_plant_clusters)}</div>
            <div><span className="text-slate-100">Inspection zones:</span> {renderObservationList(openaiObservation.inspection_zones || openaiObservation.suggested_inspection_zones)}</div>
            <div><span className="text-slate-100">Overall priority:</span> {openaiObservation.overall_priority || openaiObservation.confidence_level || "unknown"}</div>
            <div><span className="text-slate-100">Farmer summary:</span> {openaiObservation.farmer_facing_summary || "No farmer summary returned."}</div>
            <div><span className="text-slate-100">Human should verify:</span> {openaiObservation.do_not_overclaim_notes || renderObservationList(openaiObservation.human_should_verify)}</div>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <button className="rounded-xl border border-emerald-400/40 bg-emerald-500/10 px-3 py-2 text-sm font-semibold text-emerald-100" onClick={() => onObservationStatusChange?.("accepted")}>
              Accept observation
            </button>
            <button className="rounded-xl border border-rose-400/40 bg-rose-500/10 px-3 py-2 text-sm font-semibold text-rose-100" onClick={() => onObservationStatusChange?.("rejected")}>
              Reject observation
            </button>
          </div>
        </div>
      ) : null}

      <div className="mt-5 border-t border-console-border pt-4">
        <div className="mb-2 text-xs uppercase tracking-[0.24em] text-console-muted">Prompt audit trail</div>
        <div className="max-h-64 space-y-2 overflow-auto pr-1">
          {history.length === 0 ? <p className="text-sm text-console-muted">No prompt activity yet.</p> : null}
          {history.slice().reverse().map((entry) => (
            <div key={entry.id} className="rounded-xl border border-console-border bg-console-panelAlt p-3 text-xs text-console-muted">
              <div className="mb-1 flex items-center justify-between text-[11px] uppercase tracking-[0.18em] text-slate-300">
                <span>{entry.provider}</span>
                <span>{formatTime(entry.created_at)}</span>
              </div>
              <p className="mb-2 text-slate-100">{entry.prompt}</p>
              <p className="whitespace-pre-wrap">{entry.response}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
