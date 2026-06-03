import React from "react";
import type { ZoneInsight } from "../types/review";

interface ZoneInsightCardProps {
  zoneInsight: ZoneInsight;
}

export default function ZoneInsightCard({ zoneInsight }: ZoneInsightCardProps) {
  return (
    <div className="h-full rounded-2xl border border-console-border bg-console-panelAlt p-4 text-sm text-slate-100">
      <div className="mb-2 text-xs uppercase tracking-[0.24em] text-console-accent">Zone Insight</div>
      <div className="space-y-1 text-console-muted">
        <div><span className="text-slate-100">Affected:</span> {zoneInsight.affected_area_percent}%</div>
        <div><span className="text-slate-100">Cluster:</span> {zoneInsight.cluster}</div>
        <div><span className="text-slate-100">Spread:</span> {zoneInsight.spread_direction}</div>
        <div><span className="text-slate-100">Priority:</span> {zoneInsight.priority}</div>
      </div>
    </div>
  );
}
