import React from "react";
import BatchReviewConsole from "./components/BatchReviewConsole";
import SingleImageWorkbench from "./components/SingleImageWorkbench";
import AppErrorBoundary from "./components/AppErrorBoundary";
import { useReviewStore } from "./store/reviewStore";

export default function App() {
  const { mode, setMode } = useReviewStore();

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-[1680px] px-6 py-6 lg:px-8">
        <div className="mb-6 flex flex-col gap-4 rounded-3xl border border-console-border bg-gradient-to-r from-console-panel via-console-panelAlt to-slate-950 px-6 py-5 shadow-console lg:flex-row lg:items-end lg:justify-between">
          <div>
            <div className="text-xs uppercase tracking-[0.32em] text-console-accent">Chimera Inspect</div>
            <h1 className="mt-2 text-4xl font-semibold tracking-tight text-white">Operator Review Console</h1>
            <p className="mt-2 max-w-3xl text-sm text-console-muted">
              Detection ? human validation ? decision ? action. Review batches image-by-image, compare AI and human zones directly on the image, and export audit-ready decisions without losing the earlier single-image pipeline.
            </p>
          </div>
          <div className="inline-flex rounded-2xl border border-console-border bg-console-panel p-1">
            <button
              onClick={() => setMode("batch")}
              className={`rounded-xl px-4 py-2 text-sm font-semibold transition ${mode === "batch" ? "bg-console-accent/20 text-sky-100" : "text-console-muted hover:text-white"}`}
            >
              Batch review V1
            </button>
            <button
              onClick={() => setMode("single")}
              className={`rounded-xl px-4 py-2 text-sm font-semibold transition ${mode === "single" ? "bg-console-accent/20 text-sky-100" : "text-console-muted hover:text-white"}`}
            >
              Single-image flow
            </button>
          </div>
        </div>

        <AppErrorBoundary>
          {mode === "batch" ? <BatchReviewConsole /> : <SingleImageWorkbench />}
        </AppErrorBoundary>
      </div>
    </div>
  );
}
