import React from "react";
import type { ReviewStatus } from "../types/review";

interface DecisionNotesPanelProps {
  reviewStatus: ReviewStatus;
  humanDecision: string;
  humanNotes: string;
  sendRequested: boolean;
  exportRequested: boolean;
  onReviewStatusChange: (value: ReviewStatus) => void;
  onDecisionChange: (value: string) => void;
  onNotesChange: (value: string) => void;
  onSendToDrone: () => void;
  onExportTask: () => void;
}

export default function DecisionNotesPanel({ reviewStatus, humanDecision, humanNotes, sendRequested, exportRequested, onReviewStatusChange, onDecisionChange, onNotesChange, onSendToDrone, onExportTask }: DecisionNotesPanelProps) {
  return (
    <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
      <div className="mb-4 text-xs uppercase tracking-[0.24em] text-console-muted">Human Confirmation and Notes</div>
      <div className="grid gap-4 lg:grid-cols-[1fr,1.2fr]">
        <div className="space-y-4">
          <label className="block text-sm text-console-muted">
            Review status
            <select value={reviewStatus} onChange={(event) => onReviewStatusChange(event.target.value as ReviewStatus)} className="mt-2 w-full rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-slate-100 outline-none focus:border-console-accent">
              <option value="pending">Pending</option>
              <option value="needs_attention">Needs attention</option>
              <option value="reviewed">Reviewed</option>
            </select>
          </label>
          <label className="block text-sm text-console-muted">
            Human confirmation
            <input value={humanDecision} onChange={(event) => onDecisionChange(event.target.value)} className="mt-2 w-full rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-slate-100 outline-none focus:border-console-accent" placeholder="Validated hotspot in Zone A" />
          </label>
        </div>
        <label className="block text-sm text-console-muted">
          Notes
          <textarea value={humanNotes} onChange={(event) => onNotesChange(event.target.value)} className="mt-2 h-32 w-full rounded-2xl border border-console-border bg-console-panelAlt px-4 py-3 text-sm text-slate-100 outline-none focus:border-console-accent" placeholder="Audit-ready operator notes and escalation context..." />
        </label>
      </div>
      <div className="mt-4 grid gap-2 md:grid-cols-2">
        <button className={`rounded-xl border px-4 py-3 text-sm font-semibold ${sendRequested ? "border-console-success bg-console-success/15 text-emerald-100" : "border-console-border bg-console-panelAlt text-slate-100"}`} onClick={onSendToDrone}>
          {sendRequested ? "Send to Drone queued" : "Send to Drone"}
        </button>
        <button className={`rounded-xl border px-4 py-3 text-sm font-semibold ${exportRequested ? "border-console-accent bg-console-accent/15 text-sky-100" : "border-console-border bg-console-panelAlt text-slate-100"}`} onClick={onExportTask}>
          {exportRequested ? "Export Task ready" : "Export Task"}
        </button>
      </div>
    </div>
  );
}
