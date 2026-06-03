import React from "react";
import ImageUpload from "./ImageUpload";
import ProcessingStatus from "./ProcessingStatus";
import ImageComparePane from "./ImageComparePane";
import FruitEvidencePanel from "./FruitEvidencePanel";
import LeafEvidencePanel from "./LeafEvidencePanel";
import PromptAuditPanel from "./PromptAuditPanel";
import HumanDecisionPanel from "./HumanDecisionPanel";

type RuntimeBadgeState = "checking" | "connected" | "unavailable" | "missing_key" | "disabled" | "mock";

interface LeafRoi {
  roi_id?: string;
  tight_crop_path?: string;
  overlay_path?: string;
  morphology_features_json?: string;
  [key: string]: any;
}

interface CaseData {
  case_id: string;
  status: string;
  source?: { image_url?: string };
  leaf?: { overlay_url?: string; rois?: LeafRoi[] };
  fruit?: { overlay_url?: string; detections?: any[] };
}

interface RuntimeStatusPayload {
  ollama: {
    status?: string;
    error?: string;
    model?: string;
  };
  openai: {
    status?: string;
    api_key_env?: string;
  };
}

const API_BASE = ((import.meta.env.VITE_API_BASE_URL as string | undefined) || "").replace(/\/$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

function assetUrl(path?: string): string | undefined {
  if (!path) {
    return undefined;
  }
  return path.startsWith("http") ? path : `${API_BASE}${path}`;
}

function normalizeLeafRois(rois: LeafRoi[] | undefined): LeafRoi[] {
  return (rois || []).map((roi) => ({
    ...roi,
    tight_crop_path: assetUrl((roi as any).tight_crop_path_url || roi.tight_crop_path),
    overlay_path: assetUrl((roi as any).overlay_path_url || roi.overlay_path),
    context_crop_path: assetUrl((roi as any).context_crop_path_url || (roi as any).context_crop_path),
    mask_path: assetUrl((roi as any).mask_path_url || (roi as any).mask_path)
  }));
}

function badgeTone(state: RuntimeBadgeState): string {
  switch (state) {
    case "connected":
      return "text-emerald-300 border-emerald-400/30 bg-emerald-500/10";
    case "mock":
      return "text-amber-200 border-amber-400/30 bg-amber-500/10";
    case "missing_key":
    case "unavailable":
      return "text-rose-300 border-rose-400/30 bg-rose-500/10";
    case "disabled":
      return "text-console-muted border-console-border bg-console-panelAlt";
    default:
      return "text-console-muted border-console-border bg-console-panelAlt";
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

function mapRuntimeStatus(payload?: RuntimeStatusPayload) {
  const ollamaStatus = (payload?.ollama?.status || "checking").toLowerCase();
  const openaiStatus = (payload?.openai?.status || "checking").toLowerCase();

  const ollamaState: RuntimeBadgeState = ollamaStatus === "connected"
    ? "connected"
    : ollamaStatus === "mock"
      ? "mock"
      : ollamaStatus === "unavailable"
        ? "unavailable"
        : "checking";

  const openaiState: RuntimeBadgeState = openaiStatus === "ready"
    ? "connected"
    : openaiStatus === "missing_key"
      ? "missing_key"
      : openaiStatus === "disabled"
        ? "disabled"
        : openaiStatus === "unavailable"
          ? "unavailable"
          : "checking";

  return {
    ollamaState,
    ollamaDetail: payload?.ollama?.error || (payload?.ollama?.model ? `Model: ${payload.ollama.model}` : "Local Ollama runtime status"),
    openaiState,
    openaiDetail: openaiState === "missing_key"
      ? `Missing ${payload?.openai?.api_key_env || "OPENAI_API_KEY"} in the backend environment`
      : openaiState === "disabled"
        ? "GPT escalation is disabled in settings.yaml"
        : payload?.openai?.api_key_env
          ? `Using ${payload.openai.api_key_env} from the backend environment`
          : "OpenAI runtime status"
  };
}

export default function SingleImageWorkbench() {
  const [caseId, setCaseId] = React.useState<string | null>(null);
  const [caseData, setCaseData] = React.useState<CaseData | null>(null);
  const [status, setStatus] = React.useState("Idle");
  const [processing, setProcessing] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [runtimeState, setRuntimeState] = React.useState(() => mapRuntimeStatus());

  const refreshRuntimeStatus = React.useCallback(async () => {
    try {
      const res = await fetch(apiUrl("/api/runtime/status"));
      if (!res.ok) {
        throw new Error(await res.text());
      }
      const payload = await res.json();
      setRuntimeState(mapRuntimeStatus(payload));
    } catch {
      setRuntimeState({
        ollamaState: "unavailable",
        ollamaDetail: "Local backend unreachable",
        openaiState: "unavailable",
        openaiDetail: "Local backend unreachable"
      });
    }
  }, []);

  React.useEffect(() => {
    void refreshRuntimeStatus();
    const interval = window.setInterval(() => {
      void refreshRuntimeStatus();
    }, 15000);
    return () => window.clearInterval(interval);
  }, [refreshRuntimeStatus]);

  const fetchCase = async (id: string) => {
    const res = await fetch(apiUrl(`/api/cases/${id}`));
    if (!res.ok) {
      throw new Error(await res.text());
    }
    const data = await res.json();
    setCaseData(data);
    setStatus(data.status || "ready");
  };

  const handleUpload = async (file: File) => {
    setError(null);
    setStatus("Uploading");
    const body = new FormData();
    body.append("file", file);
    const res = await fetch(apiUrl("/api/cases/upload"), { method: "POST", body });
    if (!res.ok) {
      setError(await res.text());
      setStatus("Upload failed");
      return;
    }
    const data = await res.json();
    setCaseId(data.case_id);
    await fetchCase(data.case_id);
    await refreshRuntimeStatus();
  };

  const handleProcess = async () => {
    if (!caseId) return;
    setProcessing(true);
    setError(null);
    setStatus("Processing");
    const res = await fetch(apiUrl(`/api/cases/${caseId}/process`), { method: "POST" });
    setProcessing(false);
    if (!res.ok) {
      setError(await res.text());
      setStatus("Processing failed");
      return;
    }
    const data = await res.json();
    setCaseData(data.case);
    setStatus(data.status || "processed");
    await refreshRuntimeStatus();
  };

  const runLocalPrompt = async (prompt: string) => {
    if (!caseId) return;
    setError(null);
    const res = await fetch(apiUrl(`/api/cases/${caseId}/prompt/local`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt })
    });
    if (!res.ok) {
      setError(await res.text());
      return;
    }
    await fetchCase(caseId);
    await refreshRuntimeStatus();
  };

  const runChatgpt = async (prompt: string) => {
    if (!caseId) return;
    setError(null);
    const res = await fetch(apiUrl(`/api/cases/${caseId}/prompt/chatgpt`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt })
    });
    if (!res.ok) {
      setError(await res.text());
      return;
    }
    await fetchCase(caseId);
    await refreshRuntimeStatus();
  };

  const submitReview = async (decision: string, notes: string) => {
    if (!caseId) return;
    setError(null);
    const res = await fetch(apiUrl(`/api/cases/${caseId}/review`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision, notes })
    });
    if (!res.ok) {
      setError(await res.text());
      return;
    }
    await fetchCase(caseId);
  };

  return (
    <div className="single-image-shell app-shell">
      <header>
        <div>
          <p className="eyebrow">Single image pipeline</p>
          <h1>Single-Image Workbench</h1>
          <p>Preserved from the earlier flow so the existing one-image pipeline remains usable.</p>
        </div>
        <div className="flex flex-col items-end gap-3">
          <div className="flex flex-wrap justify-end gap-2 text-sm">
            <div className={`rounded-xl border px-3 py-2 ${badgeTone(runtimeState.ollamaState)}`} title={runtimeState.ollamaDetail}>
              {badgeLabel("ollama", runtimeState.ollamaState)}
            </div>
            <div className={`rounded-xl border px-3 py-2 ${badgeTone(runtimeState.openaiState)}`} title={runtimeState.openaiDetail}>
              {badgeLabel("openai", runtimeState.openaiState)}
            </div>
          </div>
          <button className="primary" onClick={handleProcess} disabled={!caseId || processing}>
            Process Image
          </button>
        </div>
      </header>
      {error ? <div className="error-banner">{error}</div> : null}
      <section className="grid">
        <ImageUpload onUpload={handleUpload} disabled={processing} />
        <ProcessingStatus status={status} isProcessing={processing} />
        <ImageComparePane sourceUrl={assetUrl(caseData?.source?.image_url)} overlayUrl={assetUrl(caseData?.leaf?.overlay_url)} />
        <FruitEvidencePanel detections={caseData?.fruit?.detections || []} overlayUrl={assetUrl(caseData?.fruit?.overlay_url)} />
        <LeafEvidencePanel rois={normalizeLeafRois(caseData?.leaf?.rois)} />
        <PromptAuditPanel onRunLocal={runLocalPrompt} onRunChatgpt={runChatgpt} disabled={!caseId} />
        <HumanDecisionPanel onSubmit={submitReview} disabled={!caseId} />
      </section>
    </div>
  );
}
