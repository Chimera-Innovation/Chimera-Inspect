import React from "react";
import type { BatchProgress, ReviewStatus } from "../types/review";

interface ReviewStatusLegendProps {
  progress?: BatchProgress;
  currentStatus?: ReviewStatus;
}

const entries = [
  { key: "reviewed", label: "Reviewed", className: "bg-console-success" },
  { key: "needs_attention", label: "Needs attention", className: "bg-console-warn" },
  { key: "pending", label: "Pending", className: "bg-slate-500" }
] as const;

export default function ReviewStatusLegend({ progress, currentStatus }: ReviewStatusLegendProps) {
  return (
    <div className="rounded-2xl border border-console-border bg-console-panelAlt p-4">
      <div className="mb-3 text-xs uppercase tracking-[0.24em] text-console-muted">Review Status</div>
      <div className="space-y-3">
        {entries.map((entry) => (
          <div key={entry.key} className="flex items-center justify-between rounded-xl border border-console-border bg-console-panel px-3 py-2 text-sm text-slate-100">
            <div className="flex items-center gap-2">
              <span className={`h-2.5 w-2.5 rounded-full ${entry.className}`} />
              <span className={currentStatus === entry.key ? "font-semibold text-white" : "text-console-muted"}>{entry.label}</span>
            </div>
            <span>{progress ? (entry.key === "reviewed" ? progress.reviewed : entry.key === "needs_attention" ? progress.needs_attention : progress.pending) : 0}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
