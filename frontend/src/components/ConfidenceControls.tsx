import React from "react";
import type { ConfidenceOverride } from "../types/review";

const options: Array<{ id: ConfidenceOverride; label: string }> = [
  { id: "increase", label: "Increase" },
  { id: "decrease", label: "Decrease" },
  { id: "reject", label: "Reject" }
];

interface ConfidenceControlsProps {
  value?: ConfidenceOverride;
  onChange: (value: ConfidenceOverride) => void;
}

export default function ConfidenceControls({ value = "none", onChange }: ConfidenceControlsProps) {
  return (
    <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
      <div className="mb-3 text-xs uppercase tracking-[0.24em] text-console-muted">Confidence Override</div>
      <div className="grid grid-cols-3 gap-2">
        {options.map((option) => (
          <button
            key={option.id}
            onClick={() => onChange(option.id)}
            className={`rounded-xl border px-3 py-3 text-sm font-semibold ${value === option.id ? "border-console-danger bg-console-danger/10 text-rose-100" : "border-console-border bg-console-panelAlt text-console-muted hover:text-slate-100"}`}
          >
            {option.label}
          </button>
        ))}
      </div>
    </div>
  );
}
