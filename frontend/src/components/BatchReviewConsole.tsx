import React from "react";
import TopToolbar from "./TopToolbar";
import ImageReviewCanvas from "./ImageReviewCanvas";
import ROISelectorTabs from "./ROISelectorTabs";
import PromptPanel from "./PromptPanel";
import AIThinkingPanel from "./AIThinkingPanel";
import RecommendedActionBar from "./RecommendedActionBar";
import DecisionNotesPanel from "./DecisionNotesPanel";
import ConfidenceControls from "./ConfidenceControls";
import ReviewStatusLegend from "./ReviewStatusLegend";
import EvidenceLayerControls from "./EvidenceLayerControls";
import PolygonInspector from "./PolygonInspector";
import CustomerPrintReport from "./CustomerPrintReport";
import { countPropagatablePolygons, useReviewStore } from "../store/reviewStore";
import type { PolygonRegion, ReviewItem, ReviewStatus, RoiKind } from "../types/review";

const API_BASE = ((import.meta.env.VITE_API_BASE_URL as string | undefined) || "").replace(/\/$/, "");

type BackendState = "checking" | "online" | "offline";
type RuntimeBadgeState = "checking" | "connected" | "unavailable" | "missing_key" | "disabled" | "mock";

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

interface RuntimeUiState {
  ollamaState: RuntimeBadgeState;
  ollamaDetail: string;
  openaiState: RuntimeBadgeState;
  openaiDetail: string;
}

const DEFAULT_RUNTIME_STATE: RuntimeUiState = {
  ollamaState: "checking",
  ollamaDetail: "Checking Ollama runtime",
  openaiState: "checking",
  openaiDetail: "Checking OpenAI runtime"
};

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

function assetUrl(path?: string | null): string {
  if (!path) {
    return "";
  }
  return path.startsWith("http") ? path : `${API_BASE}${path}`;
}

function withAssetBase(item: ReviewItem): ReviewItem {
  return {
    ...item,
    image_url: assetUrl(item.image_url),
    rgb_evidence: item.rgb_evidence
      ? {
          ...item.rgb_evidence,
          annotated_url: assetUrl(item.rgb_evidence.annotated_url),
          bed_mask_url: assetUrl(item.rgb_evidence.bed_mask_url),
          green_mask_url: assetUrl(item.rgb_evidence.green_mask_url),
          occupancy_heatmap_url: assetUrl(item.rgb_evidence.occupancy_heatmap_url || ""),
          vigor_heatmap_url: assetUrl(item.rgb_evidence.vigor_heatmap_url || ""),
          report_summary_url: assetUrl(item.rgb_evidence.report_summary_url),
        }
      : item.rgb_evidence,
    leaf_evidence: item.leaf_evidence
      ? {
          ...item.leaf_evidence,
          overlay_url: assetUrl(item.leaf_evidence.overlay_url),
          mask_url: assetUrl(item.leaf_evidence.mask_url),
          feature_summary_url: assetUrl(item.leaf_evidence.feature_summary_url),
          patch_summary_url: assetUrl(item.leaf_evidence.patch_summary_url),
          rois: item.leaf_evidence.rois.map((roi) => ({
            ...roi,
            tight_crop_url: assetUrl(roi.tight_crop_url),
            context_crop_url: assetUrl(roi.context_crop_url),
            mask_url: assetUrl(roi.mask_url),
          })),
        }
      : item.leaf_evidence,
    fruit_evidence: item.fruit_evidence
      ? {
          ...item.fruit_evidence,
          overlay_url: assetUrl(item.fruit_evidence.overlay_url),
          detections: item.fruit_evidence.detections.map((detection) => ({
            ...detection,
            crop_url: assetUrl(detection.crop_url),
            mask_url: assetUrl(detection.mask_url),
          })),
        }
      : item.fruit_evidence,
  };
}

function selectedPolygon(item: ReviewItem | null, polygonId: string | null): PolygonRegion | null {
  if (!item || !polygonId) {
    return null;
  }
  return [...item.human_polygons, ...item.ai_polygons].find((polygon) => polygon.id === polygonId) || null;
}

function needsPolygonReview(polygon: PolygonRegion): boolean {
  const status = polygon.review_status || "draft";
  return status === "draft" || status === "needs_review" || (polygon.source === "ai" && (polygon.ai_confidence || 0) < 0.65);
}

async function fetchJson(path: string, init?: RequestInit, timeoutMs = 45000) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(apiUrl(path), { ...init, signal: controller.signal });
    if (!response.ok) {
      throw new Error(await response.text());
    }
    return await response.json();
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("Request timed out while waiting for the local backend.");
    }
    throw error;
  } finally {
    window.clearTimeout(timeout);
  }
}

function resetProgress(setUploadProgress: (progress: Partial<{ total: number; selected: number; uploaded: number; label: string }>) => void, label = "Awaiting image folder") {
  setUploadProgress({ total: 0, selected: 0, uploaded: 0, label });
}

function uploadBatchWithProgress(files: File[], setUploadProgress: (progress: Partial<{ total: number; selected: number; uploaded: number; label: string }>) => void): Promise<any> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl("/api/review/batches/upload"));
    xhr.timeout = 120000;

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) {
        return;
      }
      const percent = Math.round((event.loaded / event.total) * 100);
      const uploaded = Math.max(0, Math.min(files.length, Math.round((percent / 100) * files.length)));
      setUploadProgress({ total: files.length, selected: files.length, uploaded, label: `Uploading ${files.length} images to local backend` });
    };

    xhr.onerror = () => reject(new Error("Unable to reach the local backend."));
    xhr.ontimeout = () => reject(new Error("Upload timed out while sending the image batch."));
    xhr.onabort = () => reject(new Error("Upload was aborted."));
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new Error(xhr.responseText || `Upload failed with status ${xhr.status}.`));
        return;
      }
      try {
        resolve(JSON.parse(xhr.responseText));
      } catch {
        reject(new Error("Upload completed, but the backend returned invalid JSON."));
      }
    };

    const body = new FormData();
    files.forEach((file) => body.append("files", file));
    xhr.send(body);
  });
}

function mapRuntimeStatus(payload?: RuntimeStatusPayload): RuntimeUiState {
  if (!payload) {
    return DEFAULT_RUNTIME_STATE;
  }

  const ollamaStatus = (payload.ollama?.status || "checking").toLowerCase();
  const openaiStatus = (payload.openai?.status || "checking").toLowerCase();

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

  const ollamaDetail = payload.ollama?.error || (payload.ollama?.model ? `Model: ${payload.ollama.model}` : "Local Ollama runtime status");
  const openaiDetail = openaiState === "missing_key"
    ? `Missing ${payload.openai?.api_key_env || "OPENAI_API_KEY"} in the backend environment`
    : openaiState === "disabled"
      ? "GPT escalation is disabled in settings.yaml"
      : payload.openai?.api_key_env
        ? `Using ${payload.openai.api_key_env} from the backend environment`
        : "OpenAI runtime status";

  return {
    ollamaState,
    ollamaDetail,
    openaiState,
    openaiDetail
  };
}

export default function BatchReviewConsole() {
  const {
    batch,
    currentItem,
    activeRoi,
    evidenceLayers,
    selectedPolygonId,
    drawingMode,
    drawingTool,
    draftPolygon,
    paintRoiKind,
    paintLabel,
    paintBrushSize,
    loading,
    dirty,
    error,
    uploadProgress,
    setBatchDetail,
    setLoading,
    setSaving,
    setError,
    setUploadProgress,
    replaceCurrentItem,
    updateCurrentItem,
    setActiveRoi,
    setEvidenceLayer,
    selectPolygon,
    startDrawing,
    cancelDrawing,
    addDraftPoint,
    finalizeDraft,
    saveDraftPolygon,
    setPaintTool,
    updateHumanPolygon,
    updateSelectedPolygon,
    setSelectedPolygonStatus,
    duplicateSelectedPolygon,
    softDeleteSelectedPolygon,
    mergeSelectedWithPrevious,
    splitSelectedPolygon,
    propagateSelectedToSimilar,
    undo,
    redo,
    undoStack,
    redoStack,
    setReviewStatus,
    setRecommendedAction,
    setConfidenceOverride,
    setOpenAiObservationStatus,
    clearDirty
  } = useReviewStore();

  const [backendState, setBackendState] = React.useState<BackendState>("checking");
  const [runtimeStatus, setRuntimeStatus] = React.useState<RuntimeUiState>(DEFAULT_RUNTIME_STATE);
  const autosaveTimer = React.useRef<number | null>(null);
  const skipAutosave = React.useRef(false);

  const normalizeDetail = React.useCallback((detail: any) => {
    detail.current_item = withAssetBase(detail.current_item);
    detail.batch.items = detail.batch.items.map((item: any) => ({
      ...item,
      image_url: item.image_url.startsWith("http") ? item.image_url : `${API_BASE}${item.image_url}`
    }));
    return detail;
  }, []);

  const refreshRuntimeStatus = React.useCallback(async () => {
    try {
      const payload = await fetchJson("/api/runtime/status", undefined, 5000) as RuntimeStatusPayload;
      setRuntimeStatus(mapRuntimeStatus(payload));
      setBackendState("online");
      return true;
    } catch {
      setRuntimeStatus({
        ollamaState: "unavailable",
        ollamaDetail: "Local backend unreachable",
        openaiState: "unavailable",
        openaiDetail: "Local backend unreachable"
      });
      setBackendState("offline");
      return false;
    }
  }, []);

  React.useEffect(() => {
    void refreshRuntimeStatus();
    const interval = window.setInterval(() => {
      void refreshRuntimeStatus();
    }, 15000);
    return () => window.clearInterval(interval);
  }, [refreshRuntimeStatus]);

  const persistReviewItem = React.useCallback(async (itemToPersist: ReviewItem) => {
    if (!batch) {
      return;
    }
    setSaving(true);
    try {
      const item = withAssetBase(
        await fetchJson(`/api/review/batches/${batch.batch_id}/items/${itemToPersist.id}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            review_status: itemToPersist.review_status,
            ai_polygons: itemToPersist.ai_polygons,
            human_polygons: itemToPersist.human_polygons,
            final_evidence: itemToPersist.final_evidence,
            recommended_action: itemToPersist.recommended_action,
            human_decision: itemToPersist.human_decision,
            human_notes: itemToPersist.human_notes,
            confidence_override: itemToPersist.confidence_override,
            corrective_prompt: itemToPersist.corrective_prompt,
            corrective_input: itemToPersist.corrective_input,
            openai_observation_status: itemToPersist.openai_observation_status
          })
        })
      );
      skipAutosave.current = true;
      replaceCurrentItem(item, false);
      clearDirty();
      setBackendState("online");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Unable to save review item.");
      setBackendState("offline");
    } finally {
      setSaving(false);
    }
  }, [batch, clearDirty, replaceCurrentItem, setError, setSaving]);

  const persistCurrentItem = React.useCallback(async () => {
    if (!currentItem) {
      return;
    }
    await persistReviewItem(currentItem);
  }, [currentItem, persistReviewItem]);

  const relabelSelectedPolygon = React.useCallback((roi_kind: RoiKind, label: string) => {
    updateSelectedPolygon({ roi_kind, label });
    window.setTimeout(() => {
      const latestItem = useReviewStore.getState().currentItem;
      if (latestItem) {
        void persistReviewItem(latestItem);
      }
    }, 0);
  }, [persistReviewItem, updateSelectedPolygon]);

  React.useEffect(() => {
    if (!dirty || !currentItem || skipAutosave.current) {
      skipAutosave.current = false;
      return;
    }
    if (autosaveTimer.current) {
      window.clearTimeout(autosaveTimer.current);
    }
    autosaveTimer.current = window.setTimeout(() => {
      void persistCurrentItem();
    }, 450);
    return () => {
      if (autosaveTimer.current) {
        window.clearTimeout(autosaveTimer.current);
      }
    };
  }, [currentItem, dirty, persistCurrentItem]);

  const handleUploadFiles = async (files: File[]) => {
    if (files.length === 0) {
      return;
    }
    setLoading(true);
    setError(null);
    resetProgress(setUploadProgress, "Checking local backend");
    try {
      const healthy = await refreshRuntimeStatus();
      if (!healthy) {
        throw new Error("Local backend is unavailable. Start FastAPI on port 8001 before uploading a batch.");
      }
      const detail = normalizeDetail(await uploadBatchWithProgress(files, setUploadProgress));
      setBatchDetail(detail);
      setUploadProgress({ total: files.length, selected: files.length, uploaded: files.length, label: `${files.length} images ready for review` });
      await refreshRuntimeStatus();
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "Unable to upload image batch.");
      resetProgress(setUploadProgress, "Upload failed");
      setBackendState("offline");
    } finally {
      setLoading(false);
    }
  };

  const handleLoadDemo = async () => {
    setLoading(true);
    setError(null);
    resetProgress(setUploadProgress, "Checking local backend");
    try {
      const healthy = await refreshRuntimeStatus();
      if (!healthy) {
        throw new Error("Local backend is unavailable. Start FastAPI on port 8001 before loading the demo batch.");
      }
      setUploadProgress({ total: 300, selected: 300, uploaded: 0, label: "Creating demo batch" });
      const detail = normalizeDetail(await fetchJson("/api/review/batches/demo?count=300", { method: "POST" }, 20000));
      setBatchDetail(detail);
      setUploadProgress({ uploaded: 300, total: 300, label: "Demo batch loaded" });
      await refreshRuntimeStatus();
    } catch (demoError) {
      setError(demoError instanceof Error ? demoError.message : "Unable to load demo batch.");
      resetProgress(setUploadProgress, "Demo batch failed");
      setBackendState("offline");
    } finally {
      setLoading(false);
    }
  };

  const handleLoadInput = async () => {
    setLoading(true);
    setError(null);
    resetProgress(setUploadProgress, "Checking local input folder");
    try {
      const healthy = await refreshRuntimeStatus();
      if (!healthy) {
        throw new Error("Local backend is unavailable. Start FastAPI on port 8001 before loading the input folder.");
      }
      setUploadProgress({ total: 1, selected: 1, uploaded: 0, label: "Loading D:\\Chimera-Inspect\\input" });
      const detail = normalizeDetail(await fetchJson("/api/review/batches/input", { method: "POST" }, 120000));
      setBatchDetail(detail);
      const total = detail.batch.total_items || 1;
      setUploadProgress({ uploaded: total, total, selected: total, label: `${total} RGB input image(s) ready for review` });
      await refreshRuntimeStatus();
    } catch (inputError) {
      setError(inputError instanceof Error ? inputError.message : "Unable to load input folder.");
      resetProgress(setUploadProgress, "Input folder load failed");
      setBackendState("offline");
    } finally {
      setLoading(false);
    }
  };

  const navigate = async (direction: "next" | "back") => {
    if (!batch) {
      return;
    }
    if (dirty) {
      await persistCurrentItem();
    }
    setLoading(true);
    try {
      const detail = normalizeDetail(
        await fetchJson(`/api/review/batches/${batch.batch_id}/navigate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ direction })
        })
      );
      setBatchDetail(detail);
      await refreshRuntimeStatus();
    } catch (navError) {
      setError(navError instanceof Error ? navError.message : "Unable to navigate batch.");
      setBackendState("offline");
    } finally {
      setLoading(false);
    }
  };

  React.useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
        return;
      }
      if (event.key === "ArrowRight") {
        void navigate("next");
      } else if (event.key === "ArrowLeft") {
        void navigate("back");
      } else if (event.key.toLowerCase() === "r") {
        setReviewStatus("reviewed");
      } else if (event.key.toLowerCase() === "n") {
        setReviewStatus("needs_attention");
      } else if (event.key.toLowerCase() === "p") {
        setReviewStatus("pending");
      } else if (event.key === "Delete" || event.key === "Backspace") {
        softDeleteSelectedPolygon();
      } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
        event.preventDefault();
        undo();
      } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y") {
        event.preventDefault();
        redo();
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [redo, setReviewStatus, softDeleteSelectedPolygon, undo]);

  const progressPercent = uploadProgress.total > 0 ? Math.round((uploadProgress.uploaded / uploadProgress.total) * 100) : 0;
  const reviewPercent = batch && batch.total_items > 0 ? Math.round((batch.progress.reviewed / batch.total_items) * 100) : 0;
  const reviewSummary = batch ? `Reviewed ${batch.progress.reviewed}/${batch.total_items}` : "Reviewed 0/0";
  const counterLabel = batch ? `${batch.current_index + 1}/${batch.total_items}` : "0/0";
  const loadingMessage = loading ? uploadProgress.label || "Waiting for local backend..." : null;
  const selected = selectedPolygon(currentItem, selectedPolygonId);
  const reviewRequiredCount = currentItem ? [...currentItem.ai_polygons, ...currentItem.human_polygons].filter(needsPolygonReview).length : 0;
  const propagationCandidateCount = countPropagatablePolygons(currentItem, selected);

  const runPrompt = async (provider: "local" | "chatgpt") => {
    if (!batch || !currentItem) {
      return;
    }
    const prompt = currentItem.corrective_prompt.trim() || (
      provider === "chatgpt"
        ? "Inspect this RGB drone image and return structured strawberry field observations for operator confirmation."
        : ""
    );
    if (!prompt) {
      return;
    }
    try {
      const payload = await fetchJson(`/api/review/batches/${batch.batch_id}/items/${currentItem.id}/prompt`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider, prompt })
      });
      replaceCurrentItem(withAssetBase(payload.current_item), false);
      await refreshRuntimeStatus();
    } catch (promptError) {
      setError(promptError instanceof Error ? promptError.message : "Unable to run prompt.");
      setBackendState("offline");
    }
  };

  const triggerAction = async (path: "export-task" | "send-to-drone" | "regenerate-polygons") => {
    const latestState = useReviewStore.getState();
    const latestItem = latestState.currentItem || currentItem;
    if (!batch || !latestItem) {
      return;
    }
    let itemForAction = latestItem;
    if (path === "regenerate-polygons" && latestState.drawingMode) {
      if (latestState.draftPolygon.length < 3) {
        setError("Finish the painted area with at least 3 points before rebuilding evidence.");
        return;
      }
      const savedDraftItem = saveDraftPolygon();
      if (savedDraftItem) {
        itemForAction = savedDraftItem;
        await persistReviewItem(savedDraftItem);
      }
    } else if (latestState.dirty) {
      await persistReviewItem(itemForAction);
    }
    try {
      const payload = await fetchJson(`/api/review/batches/${batch.batch_id}/items/${itemForAction.id}/${path}`, { method: "POST" });
      replaceCurrentItem(withAssetBase(payload.current_item), false);
      await refreshRuntimeStatus();
    } catch (actionError) {
      setError(actionError instanceof Error ? actionError.message : "Unable to trigger action.");
      setBackendState("offline");
    }
  };

  const printCustomerReport = async () => {
    const latestItem = useReviewStore.getState().currentItem || currentItem;
    if (!latestItem) {
      return;
    }
    if (dirty) {
      await persistReviewItem(latestItem);
    }
    window.setTimeout(() => window.print(), 100);
  };

  return (
    <>
    <div className="space-y-4 print:hidden">
      <TopToolbar
        counterLabel={counterLabel}
        progressPercent={progressPercent}
        progressLabel={uploadProgress.label}
        reviewPercent={reviewPercent}
        reviewSummary={reviewSummary}
        backendState={backendState}
        ollamaState={runtimeStatus.ollamaState}
        ollamaDetail={runtimeStatus.ollamaDetail}
        openaiState={runtimeStatus.openaiState}
        openaiDetail={runtimeStatus.openaiDetail}
        onUploadFiles={handleUploadFiles}
        onLoadInput={handleLoadInput}
        onLoadDemo={handleLoadDemo}
        onPrev={() => void navigate("back")}
        onNext={() => void navigate("next")}
        disableNav={!batch || (batch.current_index === 0 && batch.total_items <= 1)}
        busy={loading}
      />

      {error ? <div className="rounded-2xl border border-rose-500/50 bg-rose-500/10 px-4 py-3 text-sm text-rose-100">{error}</div> : null}

      <div className="grid gap-4 xl:grid-cols-[320px,minmax(0,1fr),340px]">
        <div className="space-y-4">
          <PromptPanel
            prompt={currentItem?.corrective_prompt || ""}
            correctiveInput={currentItem?.corrective_input || ""}
            drawingMode={drawingMode}
            drawingTool={drawingTool}
            draftPointCount={draftPolygon.length}
            paintRoiKind={paintRoiKind}
            paintLabel={paintLabel}
            paintBrushSize={paintBrushSize}
            onPromptChange={(value) => updateCurrentItem({ corrective_prompt: value })}
            onCorrectiveInputChange={(value) => updateCurrentItem({ corrective_input: value })}
            onPaintToolChange={setPaintTool}
            onRunLocal={() => void runPrompt("local")}
            onRunChatgpt={() => void runPrompt("chatgpt")}
            onRegeneratePolygons={() => void triggerAction("regenerate-polygons")}
            onStartDrawing={startDrawing}
            onFinishDrawing={finalizeDraft}
            onCancelDrawing={cancelDrawing}
            disabled={!currentItem || loading}
          />
        </div>

        <div className="space-y-4">
          <ImageReviewCanvas
            item={currentItem}
            activeRoi={activeRoi}
            evidenceLayers={evidenceLayers}
            selectedPolygonId={selectedPolygonId}
            drawingMode={drawingMode}
            drawingTool={drawingTool}
            draftPolygon={draftPolygon}
            paintBrushSize={paintBrushSize}
            loadingMessage={loadingMessage}
            onAddDraftPoint={addDraftPoint}
            onUpdateHumanPolygon={updateHumanPolygon}
            onSelectPolygon={selectPolygon}
          />
          <EvidenceLayerControls value={evidenceLayers} onChange={setEvidenceLayer} />
          <ROISelectorTabs activeRoi={activeRoi} onChange={setActiveRoi} />
          <PolygonInspector
            polygon={selected}
            reviewRequiredCount={reviewRequiredCount}
            propagationCandidateCount={propagationCandidateCount}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            onLabelChange={(label) => updateSelectedPolygon({ label })}
            onKindChange={(roi_kind: RoiKind) => relabelSelectedPolygon(roi_kind, roi_kind)}
            onRelabel={relabelSelectedPolygon}
            onHumanConfidenceChange={(human_confidence) => updateSelectedPolygon({ human_confidence })}
            onAccept={() => setSelectedPolygonStatus("accepted")}
            onReject={() => setSelectedPolygonStatus("rejected")}
            onDuplicate={duplicateSelectedPolygon}
            onSoftDelete={softDeleteSelectedPolygon}
            onMerge={mergeSelectedWithPrevious}
            onSplit={splitSelectedPolygon}
            onPropagate={() => {
              const changed = propagateSelectedToSimilar();
              if (!changed) {
                setError("No similar row-matched polygons were available for propagation.");
                return;
              }
              setError(null);
            }}
            onUndo={undo}
            onRedo={redo}
          />
          <RecommendedActionBar value={currentItem?.recommended_action} onChange={setRecommendedAction} />
          <div className="grid gap-4 lg:grid-cols-[1.3fr,0.7fr]">
            <DecisionNotesPanel
              reviewStatus={(currentItem?.review_status || "pending") as ReviewStatus}
              humanDecision={currentItem?.human_decision || ""}
              humanNotes={currentItem?.human_notes || ""}
              sendRequested={Boolean(currentItem?.send_to_drone_requested)}
              exportRequested={Boolean(currentItem?.export_task_requested)}
              onReviewStatusChange={setReviewStatus}
              onDecisionChange={(value) => updateCurrentItem({ human_decision: value })}
              onNotesChange={(value) => updateCurrentItem({ human_notes: value })}
              onSendToDrone={() => void triggerAction("send-to-drone")}
              onExportTask={() => void triggerAction("export-task")}
            />
            <ConfidenceControls value={currentItem?.confidence_override} onChange={setConfidenceOverride} />
          </div>
        </div>

        <div className="space-y-4">
          <AIThinkingPanel item={currentItem} activeRoi={activeRoi} onObservationStatusChange={setOpenAiObservationStatus} />
          <ReviewStatusLegend progress={batch?.progress} currentStatus={currentItem?.review_status} />
          <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
            <div className="mb-3 text-xs uppercase tracking-[0.24em] text-console-muted">Customer Printout</div>
            <button
              type="button"
              className="w-full rounded-xl border border-emerald-400/40 bg-emerald-400/10 px-4 py-3 text-sm font-semibold text-emerald-100"
              onClick={() => void printCustomerReport()}
              disabled={!currentItem}
            >
              Print customer report
            </button>
            <p className="mt-2 text-xs leading-5 text-console-muted">
              Prints a customer-facing summary with recommendation, field findings, counts, image, and operator notes.
            </p>
          </div>
          <div className="rounded-2xl border border-console-border bg-console-panel p-4 shadow-console">
            <div className="mb-3 text-xs uppercase tracking-[0.24em] text-console-muted">Detection ? Human validation ? Decision ? Action</div>
            <div className="space-y-2 text-sm text-console-muted">
              <p>Use left/right arrows to move between images.</p>
              <p>Press R, N, or P to mark Reviewed, Needs attention, or Pending.</p>
              <p>AI draft polygons are thin dashed. Human accepted is green, edited is teal, added is purple, rejected is faded red.</p>
              <p>Delete is a soft reject: it hides from final export, but stays in audit history.</p>
              <p>Use “Apply to similar” on a reviewed polygon to propagate that correction across similar evidence in the same planted row.</p>
            </div>
          </div>
        </div>
      </div>
    </div>
    <CustomerPrintReport batch={batch} item={currentItem} />
    </>
  );
}
