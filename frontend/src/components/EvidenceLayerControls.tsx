import React from "react";
import type { EvidenceLayerKey, EvidenceLayerState } from "../types/review";

const layers: Array<{ id: EvidenceLayerKey; label: string; detail: string }> = [
  { id: "aiDraft", label: "AI Draft", detail: "thin dashed model guesses" },
  { id: "humanReviewed", label: "Human Reviewed", detail: "confirmed, edited, rejected audit" },
  { id: "finalExport", label: "Final Export Layer", detail: "what reports/tasks use" }
];

interface EvidenceLayerControlsProps {
  value: EvidenceLayerState;
  onChange: (layer: EvidenceLayerKey, visible: boolean) => void;
}

export default function EvidenceLayerControls({ value, onChange }: EvidenceLayerControlsProps) {
  return (
    <div className="rounded-2xl border border-console-border bg-console-panel p-3 shadow-console">
      <div className="mb-3 text-xs uppercase tracking-[0.22em] text-console-muted">Evidence layers</div>
      <div className="grid gap-2 md:grid-cols-3">
        {layers.map((layer) => {
          const checked = value[layer.id];
          return (
            <button
              key={layer.id}
              onClick={() => onChange(layer.id, !checked)}
              className={`rounded-xl border px-3 py-3 text-left transition ${
                checked
                  ? "border-console-accent bg-console-accent/12 text-sky-100"
                  : "border-console-border bg-console-panelAlt text-console-muted"
              }`}
            >
              <div className="flex items-center justify-between gap-3">
                <span className="text-sm font-semibold">{layer.label}</span>
                <span className={`h-3 w-3 rounded-full ${checked ? "bg-emerald-400" : "bg-slate-600"}`} />
              </div>
              <div className="mt-1 text-xs text-console-muted">{layer.detail}</div>
            </button>
          );
        })}
      </div>
      <div className="mt-3 grid gap-2 text-xs text-console-muted md:grid-cols-5">
        <span className="rounded-lg bg-sky-500/10 px-2 py-1 text-sky-200">AI: dashed blue/yellow</span>
        <span className="rounded-lg bg-emerald-500/10 px-2 py-1 text-emerald-200">Accepted: green</span>
        <span className="rounded-lg bg-teal-500/10 px-2 py-1 text-teal-200">Edited: teal</span>
        <span className="rounded-lg bg-violet-500/10 px-2 py-1 text-violet-200">Added: purple</span>
        <span className="rounded-lg bg-rose-500/10 px-2 py-1 text-rose-200">Rejected: audit only</span>
      </div>
    </div>
  );
}
