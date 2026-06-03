import React from "react";

type RuntimeBadgeState = "checking" | "connected" | "unavailable" | "missing_key" | "disabled" | "mock";

interface TopToolbarProps {
  counterLabel: string;
  progressPercent: number;
  progressLabel: string;
  reviewPercent: number;
  reviewSummary: string;
  backendState: "checking" | "online" | "offline";
  ollamaState: RuntimeBadgeState;
  ollamaDetail?: string;
  openaiState: RuntimeBadgeState;
  openaiDetail?: string;
  onUploadFiles: (files: File[]) => void;
  onLoadInput: () => void;
  onLoadDemo: () => void;
  onPrev: () => void;
  onNext: () => void;
  disableNav?: boolean;
  busy?: boolean;
}

function badgeTone(state: RuntimeBadgeState): string {
  switch (state) {
    case "connected":
      return "text-emerald-300";
    case "mock":
      return "text-amber-200";
    case "missing_key":
      return "text-rose-300";
    case "unavailable":
      return "text-rose-300";
    case "disabled":
      return "text-console-muted";
    default:
      return "text-console-muted";
  }
}

function badgeLabel(kind: "ollama" | "openai", state: RuntimeBadgeState): string {
  if (kind === "ollama") {
    switch (state) {
      case "connected":
        return "Ollama connected";
      case "mock":
        return "Ollama mock mode";
      case "unavailable":
        return "Ollama unavailable";
      default:
        return "Checking Ollama";
    }
  }

  switch (state) {
    case "connected":
      return "OpenAI ready";
    case "missing_key":
      return "OpenAI key missing";
    case "disabled":
      return "OpenAI disabled";
    case "unavailable":
      return "OpenAI unavailable";
    default:
      return "Checking OpenAI";
  }
}

export default function TopToolbar({ counterLabel, progressPercent, progressLabel, reviewPercent, reviewSummary, backendState, ollamaState, ollamaDetail, openaiState, openaiDetail, onUploadFiles, onLoadInput, onLoadDemo, onPrev, onNext, disableNav, busy }: TopToolbarProps) {
  const inputRef = React.useRef<HTMLInputElement | null>(null);

  React.useEffect(() => {
    if (inputRef.current) {
      inputRef.current.setAttribute("webkitdirectory", "true");
      inputRef.current.setAttribute("directory", "true");
      inputRef.current.setAttribute("multiple", "true");
    }
  }, []);

  const backendTone = backendState === "online" ? "text-emerald-300" : backendState === "offline" ? "text-rose-300" : "text-console-muted";
  const backendLabel = backendState === "online" ? "Backend online" : backendState === "offline" ? "Backend unavailable" : "Checking backend";
  const ollamaLabel = badgeLabel("ollama", ollamaState);
  const openaiLabel = badgeLabel("openai", openaiState);

  return (
    <div className="rounded-3xl border border-console-border bg-console-panel px-5 py-4 shadow-console">
      <div className="flex flex-col gap-4 xl:flex-row xl:items-center xl:justify-between">
        <div className="flex flex-col gap-3 md:flex-row md:items-center">
          <label className="flex cursor-pointer items-center gap-3 rounded-2xl border border-console-border bg-console-panelAlt px-4 py-3 text-sm font-medium text-slate-100 hover:border-console-accent">
            <span>Upload folder / images</span>
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(event) => onUploadFiles(Array.from(event.target.files || []))}
            />
          </label>
          <button className="rounded-2xl border border-console-border bg-console-accent/10 px-4 py-3 text-sm font-medium text-sky-100 hover:border-console-accent" onClick={onLoadInput} disabled={busy}>
            Load input folder
          </button>
          <button className="rounded-2xl border border-console-border px-4 py-3 text-sm font-medium text-slate-100 hover:border-console-accent" onClick={onLoadDemo} disabled={busy}>
            Load 300-image demo
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-sm text-console-muted">
          <div className={`rounded-xl border border-console-border px-4 py-2 ${backendTone}`}>{backendLabel}</div>
          <div className={`rounded-xl border border-console-border px-4 py-2 ${badgeTone(ollamaState)}`} title={ollamaDetail || ollamaLabel}>
            {ollamaLabel}
          </div>
          <div className={`rounded-xl border border-console-border px-4 py-2 ${badgeTone(openaiState)}`} title={openaiDetail || openaiLabel}>
            {openaiLabel}
          </div>
          <div className="rounded-xl border border-console-border px-4 py-2 text-slate-100">{reviewSummary}</div>
          <div className="rounded-xl border border-console-border px-4 py-2 text-sky-100">Completion: {reviewPercent}%</div>
          <button className="rounded-xl border border-console-border px-4 py-2 text-slate-100 disabled:opacity-40" onClick={onPrev} disabled={disableNav || busy}>
            Back
          </button>
          <button className="rounded-xl border border-console-border px-4 py-2 text-slate-100 disabled:opacity-40" onClick={onNext} disabled={disableNav || busy}>
            Next
          </button>
          <div className="rounded-xl border border-console-border px-4 py-2 text-slate-100">Image Count: {counterLabel}</div>
        </div>
      </div>

      <div className="mt-4">
        <div className="mb-2 flex items-center justify-between text-xs uppercase tracking-[0.24em] text-console-muted">
          <span>Image upload status</span>
          <span>{progressLabel} · {progressPercent}%</span>
        </div>
        <div className="h-3 overflow-hidden rounded-full bg-slate-950/60">
          <div className="h-full rounded-full bg-gradient-to-r from-console-accent via-sky-300 to-console-success transition-all" style={{ width: `${progressPercent}%` }} />
        </div>
      </div>
    </div>
  );
}
