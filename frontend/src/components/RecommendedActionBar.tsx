import React from "react";
import type { RecommendedAction } from "../types/review";

const actions: Array<{ id: RecommendedAction; label: string }> = [
  { id: "spray_zone_a", label: "Spray Zone A" },
  { id: "rescan_48h", label: "Re-scan 48h" },
  { id: "ignore", label: "Ignore" }
];

interface RecommendedActionBarProps {
  value?: RecommendedAction;
  onChange: (action: RecommendedAction) => void;
}

export default function RecommendedActionBar({ value, onChange }: RecommendedActionBarProps) {
  return (
    <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
      <div className="mb-3 text-xs uppercase tracking-[0.24em] text-console-muted">Recommended Action</div>
      <div className="grid gap-2 md:grid-cols-3">
        {actions.map((action) => (
          <button
            key={action.id}
            onClick={() => onChange(action.id)}
            className={`rounded-xl border px-4 py-3 text-sm font-semibold transition ${value === action.id ? "border-console-accent bg-console-accent/15 text-sky-100" : "border-console-border bg-console-panelAlt text-console-muted hover:text-slate-100"}`}
          >
            {action.label}
          </button>
        ))}
      </div>
    </div>
  );
}
