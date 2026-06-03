import React from "react";
import type { RoiKind } from "../types/review";

const paintOptions: Array<{ kind: RoiKind; label: string; color: string }> = [
  { kind: "plant", label: "Strawberry crown", color: "#22c55e" },
  { kind: "chlorotic", label: "Chlorotic/small plant", color: "#d9f99d" },
  { kind: "weed", label: "Weeds", color: "#a78bfa" },
  { kind: "weak", label: "Weak/small plant", color: "#f59e0b" },
  { kind: "dead", label: "Brown/dead crown", color: "#f97316" },
  { kind: "gap", label: "Missing plant", color: "#ef4444" },
  { kind: "sparse", label: "Sparse canopy", color: "#f472b6" },
  { kind: "bed", label: "Plant bed", color: "#38bdf8" },
  { kind: "zone", label: "Priority zone", color: "#fb7185" }
];

interface PromptPanelProps {
  prompt: string;
  correctiveInput: string;
  drawingMode: boolean;
  drawingTool: "polygon" | "paint";
  draftPointCount: number;
  paintRoiKind: RoiKind;
  paintLabel: string;
  paintBrushSize: number;
  onPromptChange: (value: string) => void;
  onCorrectiveInputChange: (value: string) => void;
  onPaintToolChange: (patch: Partial<{ paintRoiKind: RoiKind; paintLabel: string; paintBrushSize: number }>) => void;
  onRunLocal: () => void;
  onRunChatgpt: () => void;
  onRegeneratePolygons: () => void;
  onStartDrawing: (tool?: "polygon" | "paint") => void;
  onFinishDrawing: () => void;
  onCancelDrawing: () => void;
  disabled?: boolean;
}

export default function PromptPanel({
  prompt,
  correctiveInput,
  drawingMode,
  drawingTool,
  draftPointCount,
  paintRoiKind,
  paintLabel,
  paintBrushSize,
  onPromptChange,
  onCorrectiveInputChange,
  onPaintToolChange,
  onRunLocal,
  onRunChatgpt,
  onRegeneratePolygons,
  onStartDrawing,
  onFinishDrawing,
  onCancelDrawing,
  disabled
}: PromptPanelProps) {
  return (
    <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
      <div className="mb-4 text-xs uppercase tracking-[0.24em] text-console-muted">Prompt + Human corrective input</div>
      <label className="mb-4 block text-sm text-console-muted">
        Prompt input
        <textarea
          value={prompt}
          onChange={(event) => onPromptChange(event.target.value)}
          className="mt-2 h-28 w-full rounded-2xl border border-console-border bg-console-panelAlt px-4 py-3 text-sm text-slate-100 outline-none focus:border-console-accent"
          placeholder="Ask the local model why this zone was flagged, what changed, or whether the overlay aligns with the visible issue."
        />
      </label>
      <div className="grid grid-cols-2 gap-2">
        <button className="rounded-xl border border-console-border bg-console-panelAlt px-3 py-2 text-sm font-medium text-slate-100" onClick={onRunLocal} disabled={disabled || !prompt}>
          Ask Ollama
        </button>
        <button className="rounded-xl border border-console-border bg-console-accent/15 px-3 py-2 text-sm font-medium text-sky-100" onClick={onRunChatgpt} disabled={disabled}>
          Ask OpenAI
        </button>
      </div>
      <label className="mt-5 block text-sm text-console-muted">
        Human corrective input
        <textarea
          value={correctiveInput}
          onChange={(event) => onCorrectiveInputChange(event.target.value)}
          className="mt-2 h-28 w-full rounded-2xl border border-console-border bg-console-panelAlt px-4 py-3 text-sm text-slate-100 outline-none focus:border-console-accent"
          placeholder="Describe what the AI missed, note a field condition, or capture operator context before export."
        />
      </label>
      <div className="mt-4 rounded-2xl border border-console-border bg-console-panelAlt p-3 text-xs text-console-muted">
        <div className="mb-3 uppercase tracking-[0.2em] text-slate-300">Paint evidence</div>
        <div className="mb-3">
          {drawingMode
            ? drawingTool === "paint"
              ? `Paint active: ${draftPointCount} brush points captured. Drag on the image, then finish.`
              : `Polygon active: ${draftPointCount} vertices placed. Click the image to add points.`
            : "Choose what the area is, then paint or draw it directly on the image."}
        </div>
        <div className="mb-3 grid grid-cols-2 gap-2">
          {paintOptions.map((option) => (
            <button
              key={option.kind}
              className={`rounded-xl border px-3 py-2 text-left text-slate-100 ${paintRoiKind === option.kind ? "border-console-accent bg-console-accent/15" : "border-console-border"}`}
              onClick={() => onPaintToolChange({ paintRoiKind: option.kind, paintLabel: option.label })}
              disabled={disabled}
              type="button"
            >
              <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: option.color }} />
              {option.label}
            </button>
          ))}
        </div>
        <label className="mb-3 block">
          Custom label
          <input
            value={paintLabel}
            onChange={(event) => onPaintToolChange({ paintLabel: event.target.value })}
            className="mt-1 w-full rounded-xl border border-console-border bg-slate-950/40 px-3 py-2 text-slate-100 outline-none focus:border-console-accent"
            placeholder="Example: broadleaf weeds, bad annotation, healthy crown"
            disabled={disabled}
          />
        </label>
        <label className="mb-3 block">
          Brush size: {paintBrushSize}px
          <input
            type="range"
            min={8}
            max={60}
            step={2}
            value={paintBrushSize}
            onChange={(event) => onPaintToolChange({ paintBrushSize: Number(event.target.value) })}
            className="mt-1 w-full"
            disabled={disabled}
          />
        </label>
        <div className="grid grid-cols-2 gap-2">
          <button className="rounded-xl border border-console-border px-3 py-2 text-slate-100" onClick={() => onStartDrawing("paint")} disabled={disabled || drawingMode}>
            Paint area
          </button>
          <button className="rounded-xl border border-console-border px-3 py-2 text-slate-100" onClick={() => onStartDrawing("polygon")} disabled={disabled || drawingMode}>
            Draw polygon
          </button>
        </div>
        <div className="mt-2 grid grid-cols-2 gap-2">
          <button className="rounded-xl border border-console-border px-3 py-2 text-slate-100" onClick={onFinishDrawing} disabled={disabled || !drawingMode || draftPointCount < 3}>
            Save painted area
          </button>
          <button className="rounded-xl border border-console-border px-3 py-2 text-slate-100" onClick={onCancelDrawing} disabled={disabled || (!drawingMode && draftPointCount === 0)}>
            Clear
          </button>
        </div>
        <button
          className="mt-3 w-full rounded-xl border border-emerald-400/40 bg-emerald-400/10 px-3 py-2 text-sm font-semibold text-emerald-100 disabled:opacity-40"
          onClick={onRegeneratePolygons}
          disabled={disabled}
        >
          Rebuild evidence from corrections
        </button>
        <div className="mt-2 text-[11px] leading-4 text-console-muted">
          Rejected AI stays in the audit trail, but only accepted or human-corrected evidence goes to final export.
        </div>
      </div>
    </div>
  );
}
