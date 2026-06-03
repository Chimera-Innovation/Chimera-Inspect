import React from "react";
import QRCode from "qrcode";
import type { ReviewBatch, ReviewItem } from "../types/review";

interface CustomerPrintReportProps {
  batch: ReviewBatch | null;
  item: ReviewItem | null;
}

interface ReportMetric {
  key: string;
  label: string;
  count: number | string;
  percent?: number;
  meaning: string;
}

interface ReportMetrics {
  total_visible_plants: number;
  healthy_plants: number;
  weak_plants: number;
  chlorotic_plants: number;
  brown_dead_crowns: number;
  missing_plants: number;
  weeds_detected: number;
  issue_plants: number;
  estimated_issue_percentage: number;
  estimated_healthy_percentage: number;
  canopy_uniformity_score: number;
  inspection_priority_score: number;
  weed_pressure: "Low" | "Moderate" | "High";
  healthSummary: string;
  priorityText: string;
  operationalLines: string[];
  metricCards: ReportMetric[];
}

const actionLabels: Record<string, string> = {
  spray_zone_a: "Targeted treatment may be useful in marked zones",
  rescan_48h: "Re-scan and compare this area within 48 hours",
  ignore: "Continue regular monitoring"
};

function clamp(value: number, min = 0, max = 100): number {
  return Math.min(max, Math.max(min, value));
}

function roundPercent(value: number): number {
  return Math.round(clamp(value));
}

function numberFrom(counts: Record<string, any> | undefined | null, key: string): number {
  const value = Number(counts?.[key] || 0);
  return Number.isFinite(value) ? value : 0;
}

function countsFrom(item: ReviewItem): { reportCounts: Record<string, any>; baselineCounts: Record<string, any> } {
  const finalCounts = item.final_evidence?.counts;
  const hasFinalCounts = finalCounts && typeof finalCounts === "object";
  return {
    reportCounts: hasFinalCounts ? finalCounts as Record<string, any> : item.rgb_evidence?.counts || {},
    baselineCounts: item.rgb_evidence?.counts || {}
  };
}

export function buildFarmerReportMetrics(item: ReviewItem): ReportMetrics {
  const { reportCounts, baselineCounts } = countsFrom(item);
  const weak_plants = numberFrom(reportCounts, "weak_plants");
  const chlorotic_plants = numberFrom(reportCounts, "chlorotic_plants");
  const brown_dead_crowns = numberFrom(reportCounts, "brown_dead_crowns");
  const missing_plants = numberFrom(reportCounts, "missing_gaps");
  const weeds_detected = numberFrom(reportCounts, "weed_zones");
  const priorityZones = numberFrom(reportCounts, "concern_zones");
  const sparseZones = numberFrom(reportCounts, "sparse_zones");
  const fallbackPlants = numberFrom(reportCounts, "plants") + weak_plants + chlorotic_plants + brown_dead_crowns + missing_plants;
  const total_visible_plants = numberFrom(baselineCounts, "plants") || fallbackPlants;
  const issue_plants = weak_plants + chlorotic_plants + brown_dead_crowns + missing_plants;
  const healthy_plants = Math.max(total_visible_plants - issue_plants, 0);
  const issueDenominator = Math.max(total_visible_plants + missing_plants, 1);
  const estimated_issue_percentage = roundPercent((issue_plants / issueDenominator) * 100);
  const estimated_healthy_percentage = roundPercent((healthy_plants / Math.max(total_visible_plants, 1)) * 100);
  const gapPenalty = Math.min(20, missing_plants * 2);
  const sparseZonePenalty = Math.min(15, sparseZones * 1.5);
  const canopy_uniformity_score = Math.round(clamp(100 - estimated_issue_percentage - gapPenalty - sparseZonePenalty));
  const inspection_priority_score = Math.round(clamp(
    estimated_issue_percentage * 1.2 +
    brown_dead_crowns * 8 +
    missing_plants * 4 +
    weeds_detected * 2 +
    priorityZones * 8
  ));
  const weed_pressure = weeds_detected >= 8 ? "High" : weeds_detected >= 3 ? "Moderate" : "Low";
  const priority = String(item.final_evidence?.priority || item.zone_insight.priority || "LOW").toUpperCase();
  const priorityText = priority === "HIGH"
    ? "Field verification is recommended soon to prevent possible expansion."
    : priority === "MEDIUM"
      ? "Specific zones may benefit from follow-up inspection within 5-7 days."
      : "Continue monitoring during regular scouting.";
  const healthSummary = estimated_issue_percentage <= 10
    ? "Most plants appear healthy."
    : estimated_issue_percentage <= 25
      ? "Localized variability detected."
      : estimated_issue_percentage <= 50
        ? "Moderate unevenness detected."
        : "Significant visible variability detected.";

  const operationalLines = [
    weak_plants || chlorotic_plants ? "Recheck weak or yellowing plants on the next flight." : "",
    estimated_issue_percentage > 10 || canopy_uniformity_score < 80 ? "Verify irrigation consistency where plant vigor looks uneven." : "",
    missing_plants ? "Inspect planting gaps for canopy continuity and yield consistency." : "",
    weeds_detected ? "Monitor or treat weed pressure based on field conditions and timing." : "",
    brown_dead_crowns ? "Escalate field verification where brown or dead crowns are visible." : "",
    !issue_plants && !weeds_detected ? "Maintain normal scouting cadence and compare this area on the next flight." : ""
  ].filter(Boolean);

  const metricCards: ReportMetric[] = [
    {
      key: "healthy_plants",
      label: "Healthy plants",
      count: healthy_plants,
      percent: estimated_healthy_percentage,
      meaning: estimated_healthy_percentage >= 75 ? "Most visible plants appear healthy." : "Healthy plants are present, but variability is visible."
    },
    {
      key: "weak_chlorotic",
      label: "Weak / chlorotic plants",
      count: weak_plants + chlorotic_plants,
      percent: roundPercent(((weak_plants + chlorotic_plants) / Math.max(total_visible_plants, 1)) * 100),
      meaning: "Some plants show reduced vigor or early yellowing."
    },
    {
      key: "brown_dead_crowns",
      label: "Brown/dead crowns",
      count: brown_dead_crowns,
      percent: roundPercent((brown_dead_crowns / Math.max(total_visible_plants, 1)) * 100),
      meaning: brown_dead_crowns ? "Brown or dead crowns should be verified in the field." : "No brown/dead crown issue was marked in this image."
    },
    {
      key: "missing_plants",
      label: "Missing plants / gaps",
      count: missing_plants,
      percent: roundPercent((missing_plants / issueDenominator) * 100),
      meaning: "Gaps may reduce canopy continuity and yield consistency."
    },
    {
      key: "weeds_detected",
      label: "Weed pressure",
      count: weed_pressure,
      meaning: "Weeds are reported as pressure and monitored separately from plant health."
    }
  ];

  return {
    total_visible_plants,
    healthy_plants,
    weak_plants,
    chlorotic_plants,
    brown_dead_crowns,
    missing_plants,
    weeds_detected,
    issue_plants,
    estimated_issue_percentage,
    estimated_healthy_percentage,
    canopy_uniformity_score,
    inspection_priority_score,
    weed_pressure,
    healthSummary,
    priorityText,
    operationalLines,
    metricCards
  };
}

function reportImage(item: ReviewItem): string {
  return item.rgb_evidence?.annotated_url || item.image_url;
}

function todayLabel(): string {
  return new Date().toLocaleDateString(undefined, {
    year: "numeric",
    month: "long",
    day: "numeric"
  });
}

function percentLabel(value?: number): string {
  return typeof value === "number" ? `~${value}%` : "";
}

function safeSummary(item: ReviewItem, metrics: ReportMetrics): string {
  const notes = item.human_notes?.trim();
  if (notes) {
    return notes;
  }
  const decision = item.human_decision?.trim();
  if (decision) {
    return decision;
  }
  return `${metrics.estimated_issue_percentage}% of visible plant positions appear affected in this image.`;
}

function locationMapUrl(item: ReviewItem): string {
  const location = item.location;
  if (location?.available && typeof location.latitude === "number" && typeof location.longitude === "number") {
    return location.map_url || `https://maps.google.com/?q=${location.latitude},${location.longitude}`;
  }
  return "";
}

function LocationBlock({ item }: { item: ReviewItem }) {
  const mapUrl = locationMapUrl(item);
  const [qrDataUrl, setQrDataUrl] = React.useState("");

  React.useEffect(() => {
    let active = true;
    if (!mapUrl) {
      setQrDataUrl("");
      return;
    }
    QRCode.toDataURL(mapUrl, { margin: 1, width: 120 })
      .then((value) => {
        if (active) {
          setQrDataUrl(value);
        }
      })
      .catch(() => {
        if (active) {
          setQrDataUrl("");
        }
      });
    return () => {
      active = false;
    };
  }, [mapUrl]);

  if (!mapUrl) {
    return (
      <div className="print-report-card print-location-card">
        <h2>Location</h2>
        <p>Location unavailable from image metadata.</p>
      </div>
    );
  }

  return (
    <div className="print-report-card print-location-card">
      <h2>Location</h2>
      <div className="print-location-row">
        {qrDataUrl ? <img src={qrDataUrl} alt="Field location QR code" /> : null}
        <div>
          <p>{item.location?.latitude?.toFixed(6)}, {item.location?.longitude?.toFixed(6)}</p>
          <p className="print-map-url">{mapUrl}</p>
        </div>
      </div>
    </div>
  );
}

export default function CustomerPrintReport({ batch, item }: CustomerPrintReportProps) {
  if (!item) {
    return null;
  }

  const metrics = buildFarmerReportMetrics(item);
  const priority = String(item.final_evidence?.priority || item.zone_insight.priority || "LOW").toUpperCase();
  const action = actionLabels[item.recommended_action] || item.recommended_action;

  return (
    <section className="customer-print-report">
      <header className="print-report-header">
        <div>
          <div className="print-kicker">Chimera Inspect</div>
          <h1>Field Health Summary</h1>
          <p>{batch?.name || "Inspection batch"} / {item.filename}</p>
        </div>
        <div className="print-report-meta">
          <div>{todayLabel()}</div>
          <strong>{priority} priority</strong>
        </div>
      </header>

      <figure className="print-report-figure">
        <img src={reportImage(item)} alt="Reviewed field evidence" />
        <figcaption>Reviewed field image with operator-confirmed findings summarized below.</figcaption>
      </figure>

      <div className="print-report-grid print-summary-grid">
        <div className="print-report-card print-health-summary">
          <h2>Field Health Summary</h2>
          <p className="print-report-action">{metrics.healthSummary}</p>
          <p>{safeSummary(item, metrics)}</p>
        </div>
        <div className="print-report-card">
          <h2>Coverage Metrics</h2>
          <div className="print-coverage-grid">
            <div><strong>{metrics.total_visible_plants}</strong><span>Plants reviewed</span></div>
            <div><strong>{metrics.issue_plants}</strong><span>Affected plants/positions</span></div>
            <div><strong>{metrics.estimated_issue_percentage}%</strong><span>Visible bed affected</span></div>
            <div><strong>{metrics.canopy_uniformity_score}</strong><span>Canopy uniformity score</span></div>
          </div>
        </div>
      </div>

      <div className="print-count-grid print-metric-grid">
        {metrics.metricCards.map((metric) => (
          <div key={metric.key} className="print-count-card">
            <span>{metric.label}</span>
            <strong>{metric.count}{metric.percent !== undefined ? <small> {percentLabel(metric.percent)}</small> : null}</strong>
            <p>{metric.meaning}</p>
          </div>
        ))}
      </div>

      <div className="print-report-grid">
        <div className="print-report-card">
          <h2>What this likely means operationally</h2>
          <ul className="print-action-list">
            {metrics.operationalLines.map((line) => <li key={line}>{line}</li>)}
          </ul>
        </div>
        <div className="print-report-card">
          <h2>Priority / Recommended Action</h2>
          <p className="print-report-action">{action}</p>
          <p>{metrics.priorityText}</p>
          <p>Inspection priority score: {metrics.inspection_priority_score}/100.</p>
        </div>
      </div>

      <LocationBlock item={item} />

      <footer className="print-report-footer">
        Imagery highlights visible conditions only. Field verification is required before treatment decisions.
      </footer>
    </section>
  );
}
