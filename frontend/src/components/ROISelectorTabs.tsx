import React from "react";
import type { ActiveRoi } from "../types/review";

const tabs: Array<{ id: ActiveRoi; label: string }> = [
  { id: "all", label: "All evidence" },
  { id: "plant", label: "Crowns" },
  { id: "chlorotic", label: "Chlorotic plants" },
  { id: "bed", label: "Plant beds" },
  { id: "row", label: "Row axes" },
  { id: "expected", label: "Expected crowns" },
  { id: "gap", label: "Missing gaps" },
  { id: "weak", label: "Weak plants" },
  { id: "dead", label: "Brown/dead" },
  { id: "sparse", label: "Sparse zones" },
  { id: "weed", label: "Weeds" },
  { id: "zone", label: "Priority zones" }
];

interface ROISelectorTabsProps {
  activeRoi: ActiveRoi;
  onChange: (roi: ActiveRoi) => void;
}

export default function ROISelectorTabs({ activeRoi, onChange }: ROISelectorTabsProps) {
  return (
    <div className="flex flex-wrap gap-2 rounded-2xl border border-console-border bg-console-panel p-2">
      {tabs.map((tab) => {
        const active = tab.id === activeRoi;
        return (
          <button
            key={tab.id}
            onClick={() => onChange(tab.id)}
            className={`min-w-[128px] flex-1 rounded-xl border px-3 py-3 text-sm font-semibold transition md:min-w-[138px] ${active ? "border-console-accent bg-console-accent/10 text-sky-100" : "border-console-border bg-console-panelAlt text-console-muted hover:text-slate-100"}`}
          >
            {tab.label}
          </button>
        );
      })}
    </div>
  );
}
