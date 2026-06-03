import React from "react";
import type { PolygonRegion, RoiKind } from "../types/review";

const roiOptions: Array<{ id: RoiKind; label: string }> = [
  { id: "plant", label: "Crown" },
  { id: "chlorotic", label: "Chlorotic/small plant" },
  { id: "bed", label: "Strawberry planted bed" },
  { id: "row", label: "Row centerline" },
  { id: "expected", label: "Expected crown slot" },
  { id: "gap", label: "Missing gap" },
  { id: "weak", label: "Weak plant" },
  { id: "dead", label: "Brown/dead crown" },
  { id: "sparse", label: "Sparse canopy zone" },
  { id: "weed", label: "Weed zone" },
  { id: "zone", label: "Priority zone" },
  { id: "fruit", label: "Fruit" },
  { id: "flower", label: "Flower" },
  { id: "ripeness", label: "Ripeness" }
];

const quickRelabelOptions: Array<{ id: RoiKind; label: string; color: string }> = [
  { id: "plant", label: "Strawberry crown", color: "#22c55e" },
  { id: "chlorotic", label: "Chlorotic/small plant", color: "#d9f99d" },
  { id: "bed", label: "Plant bed", color: "#38bdf8" },
  { id: "weed", label: "Weed zone", color: "#a78bfa" },
  { id: "weak", label: "Weak plant", color: "#f59e0b" },
  { id: "dead", label: "Brown/dead crown", color: "#f97316" },
  { id: "gap", label: "Missing plant", color: "#ef4444" },
  { id: "sparse", label: "Sparse canopy", color: "#f472b6" },
  { id: "zone", label: "Priority zone", color: "#fb7185" }
];

interface PolygonInspectorProps {
  polygon: PolygonRegion | null;
  reviewRequiredCount: number;
  propagationCandidateCount: number;
  canUndo: boolean;
  canRedo: boolean;
  onLabelChange: (label: string) => void;
  onKindChange: (kind: RoiKind) => void;
  onRelabel: (kind: RoiKind, label: string) => void;
  onHumanConfidenceChange: (confidence: number) => void;
  onAccept: () => void;
  onReject: () => void;
  onDuplicate: () => void;
  onSoftDelete: () => void;
  onMerge: () => void;
  onSplit: () => void;
  onPropagate: () => void;
  onUndo: () => void;
  onRedo: () => void;
}

export default function PolygonInspector({
  polygon,
  reviewRequiredCount,
  propagationCandidateCount,
  canUndo,
  canRedo,
  onLabelChange,
  onKindChange,
  onRelabel,
  onHumanConfidenceChange,
  onAccept,
  onReject,
  onDuplicate,
  onSoftDelete,
  onMerge,
  onSplit,
  onPropagate,
  onUndo,
  onRedo
}: PolygonInspectorProps) {
  return (
    <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="text-xs uppercase tracking-[0.22em] text-console-muted">Polygon review</div>
        <div className="rounded-lg border border-amber-400/30 bg-amber-400/10 px-2 py-1 text-xs font-semibold text-amber-100">
          {reviewRequiredCount} require review
        </div>
      </div>

      {!polygon ? (
        <div className="rounded-xl border border-console-border bg-console-panelAlt p-3 text-sm text-console-muted">
          Click an AI or human polygon to inspect it. AI drafts stay in the audit trail; rejection only removes them from final export.
        </div>
      ) : (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2 text-xs text-console-muted">
            <div className="rounded-lg bg-console-panelAlt px-2 py-2">Source: <span className="text-slate-100">{polygon.source}</span></div>
            <div className="rounded-lg bg-console-panelAlt px-2 py-2">Status: <span className="text-slate-100">{polygon.review_status || "draft"}</span></div>
            <div className="rounded-lg bg-console-panelAlt px-2 py-2">AI conf: <span className="text-slate-100">{Math.round((polygon.ai_confidence || 0) * 100)}%</span></div>
            <div className="rounded-lg bg-console-panelAlt px-2 py-2">Export: <span className="text-slate-100">{polygon.exportable === false ? "no" : "yes"}</span></div>
            <div className="rounded-lg bg-console-panelAlt px-2 py-2">Bed: <span className="text-slate-100">{polygon.bed_id || "n/a"}</span></div>
            <div className="rounded-lg bg-console-panelAlt px-2 py-2">Row: <span className="text-slate-100">{polygon.row_id || "n/a"}</span></div>
          </div>

          <label className="block text-xs uppercase tracking-[0.16em] text-console-muted">
            Label
            <input
              value={polygon.label}
              onChange={(event) => onLabelChange(event.target.value)}
              className="mt-1 w-full rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm normal-case tracking-normal text-slate-100 outline-none focus:border-console-accent"
            />
          </label>

          <label className="block text-xs uppercase tracking-[0.16em] text-console-muted">
            Category
            <select
              value={polygon.roi_kind}
              onChange={(event) => {
                const nextKind = event.target.value as RoiKind;
                const option = roiOptions.find((row) => row.id === nextKind);
                onRelabel(nextKind, option?.label || nextKind);
              }}
              className="mt-1 w-full rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm normal-case tracking-normal text-slate-100 outline-none focus:border-console-accent"
            >
              {roiOptions.map((option) => (
                <option key={option.id} value={option.id}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>

          <div className="rounded-xl border border-console-border bg-console-panelAlt p-3">
            <div className="mb-2 text-xs uppercase tracking-[0.16em] text-console-muted">Quick relabel</div>
            <div className="grid grid-cols-2 gap-2">
              {quickRelabelOptions.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  className={`rounded-lg border px-2 py-2 text-left text-xs font-semibold text-slate-100 ${
                    polygon.roi_kind === option.id ? "border-console-accent bg-console-accent/20" : "border-console-border bg-slate-950/30"
                  }`}
                  onClick={() => onRelabel(option.id, option.label)}
                >
                  <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: option.color }} />
                  {option.label}
                </button>
              ))}
            </div>
            {polygon.source === "ai" ? (
              <div className="mt-2 text-[11px] leading-4 text-console-muted">
                Relabeling an AI polygon creates a human override with the same shape for rebuild/export.
              </div>
            ) : null}
          </div>

          <label className="block text-xs uppercase tracking-[0.16em] text-console-muted">
            Human confidence {Math.round((polygon.human_confidence ?? 1) * 100)}%
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={polygon.human_confidence ?? 1}
              onChange={(event) => onHumanConfidenceChange(Number(event.target.value))}
              className="mt-2 w-full"
            />
          </label>

          {polygon.why_detected ? (
            <div className="rounded-xl border border-console-border bg-console-panelAlt p-3 text-xs text-console-muted">
              <div className="mb-1 uppercase tracking-[0.16em] text-slate-300">Why detected</div>
              <div>{polygon.why_detected}</div>
            </div>
          ) : null}

          {polygon.triggering_features?.length ? (
            <div className="rounded-xl border border-console-border bg-console-panelAlt p-3 text-xs text-console-muted">
              <div className="mb-2 uppercase tracking-[0.16em] text-slate-300">Trigger evidence</div>
              <div className="space-y-1">
                {polygon.triggering_features.slice(0, 10).map((feature, index) => (
                  <div key={`${polygon.id}_feature_${index}`} className="rounded-lg bg-slate-950/40 px-2 py-1">
                    {feature}
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          <div className="grid grid-cols-2 gap-2">
            <button className="rounded-xl bg-emerald-500/15 px-3 py-2 text-sm font-semibold text-emerald-100" onClick={onAccept}>Approve</button>
            <button className="rounded-xl bg-rose-500/15 px-3 py-2 text-sm font-semibold text-rose-100" onClick={onReject}>Reject</button>
            <button className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm text-slate-100" onClick={onDuplicate}>Duplicate</button>
            <button className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-sm text-rose-100" onClick={onSoftDelete}>Soft delete</button>
            <button className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm text-slate-100" onClick={onMerge}>Merge prev</button>
            <button className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm text-slate-100" onClick={onSplit}>Split</button>
          </div>

          <button
            className="w-full rounded-xl border border-console-accent/40 bg-console-accent/10 px-3 py-2 text-sm font-semibold text-sky-100 disabled:opacity-40"
            onClick={onPropagate}
            disabled={propagationCandidateCount === 0}
          >
            {propagationCandidateCount > 0
              ? `Apply to ${propagationCandidateCount} similar polygon${propagationCandidateCount === 1 ? "" : "s"} in this row`
              : "No similar polygons in this row"}
          </button>
        </div>
      )}

      <div className="mt-3 grid grid-cols-2 gap-2">
        <button className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm text-slate-100 disabled:opacity-40" disabled={!canUndo} onClick={onUndo}>Undo</button>
        <button className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm text-slate-100 disabled:opacity-40" disabled={!canRedo} onClick={onRedo}>Redo</button>
      </div>
    </div>
  );
}
