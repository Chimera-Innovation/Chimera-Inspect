#!/usr/bin/env python3
"""Build a lightweight static visual UI for leaf review cases."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Dict, List

from artifact_paths import ImageArtifactPaths
from batch_utils import normalize_manifest_row, read_manifest_rows, select_manifest_rows, write_json


CSS = """
:root {
  --bg: #f5f3ec;
  --card: #fffdf7;
  --line: #d8d0c2;
  --text: #222018;
  --muted: #6d6659;
  --accent: #476c4b;
  --warn: #b66a17;
  --high: #ad2f2f;
}
body {
  margin: 0;
  font-family: "Segoe UI", Arial, sans-serif;
  background: linear-gradient(180deg, #f6f4ec 0%, #efe7d4 100%);
  color: var(--text);
}
header {
  padding: 28px 32px 18px;
  border-bottom: 1px solid var(--line);
}
header h1 {
  margin: 0 0 8px;
  font-size: 28px;
}
header p {
  margin: 0;
  color: var(--muted);
}
main {
  padding: 24px 24px 40px;
}
.case-card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 18px;
  margin-bottom: 20px;
  box-shadow: 0 10px 30px rgba(30, 28, 19, 0.06);
}
.case-header {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  align-items: center;
  margin-bottom: 14px;
}
.case-header h2 {
  margin: 0;
  font-size: 18px;
}
.badges {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.badge {
  font-size: 12px;
  padding: 5px 9px;
  border-radius: 999px;
  border: 1px solid transparent;
  background: #eef3ea;
  color: #25422a;
}
.badge.warn { background: #fff2dd; color: #7c4b13; }
.badge.high { background: #ffe1e1; color: #7f1717; }
.grid {
  display: grid;
  grid-template-columns: minmax(320px, 48%) minmax(280px, 52%);
  gap: 18px;
}
.panel img, .thumb img {
  width: 100%;
  border-radius: 12px;
  border: 1px solid var(--line);
  background: #f0eee8;
}
.panel .empty {
  min-height: 240px;
  border: 1px dashed var(--line);
  border-radius: 12px;
  display: grid;
  place-items: center;
  color: var(--muted);
}
.summary p, .summary ul, .summary table {
  margin-top: 0;
}
.summary h3 {
  margin: 0 0 8px;
  font-size: 15px;
}
.summary p, .summary li, .summary td, .summary th {
  font-size: 14px;
  line-height: 1.45;
}
.summary ul {
  padding-left: 18px;
  color: var(--muted);
}
.roi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 12px;
  margin-top: 14px;
}
.thumb {
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 10px;
  background: #fffaf0;
}
.thumb h4 {
  margin: 0 0 8px;
  font-size: 13px;
}
.thumb p {
  margin: 6px 0 0;
  font-size: 12px;
  color: var(--muted);
}
.meta {
  margin-top: 10px;
  color: var(--muted);
}
@media (max-width: 980px) {
  .grid {
    grid-template-columns: 1fr;
  }
}
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--review-queue-jsonl", type=Path, default=None)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--image-id-filter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser


def read_json(path: Path, default: object = None) -> object:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    if path is None or not path.exists():
        return []
    rows: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def relpath(target: str, output_dir: Path) -> str:
    if not target:
        return ""
    try:
        return os.path.relpath(target, output_dir).replace("\\", "/")
    except Exception:
        return target.replace("\\", "/")


def risk_badge(risk: str) -> str:
    risk = risk or "review_recommended"
    cls = "high" if risk in {"high", "review_recommended"} else ("warn" if risk == "medium" else "")
    return f'<span class="badge {cls}">{html.escape(risk)}</span>'


def image_html(target: str, output_dir: Path, alt: str) -> str:
    if not target or not Path(target).exists():
        return '<div class="empty">No image available</div>'
    return f'<img src="{html.escape(relpath(target, output_dir))}" alt="{html.escape(alt)}" />'


def roi_cards(contract: Dict[str, object], output_dir: Path, max_items: int = 6) -> str:
    rois = list(contract.get("rois") or [])[:max_items]
    cards = []
    for roi in rois:
        thumb_path = str(roi.get("overlay_path") or roi.get("context_crop_path") or roi.get("tight_crop_path") or "")
        cards.append(
            "".join(
                [
                    '<article class="thumb">',
                    f"<h4>{html.escape(str(roi.get('roi_id') or 'unknown_roi'))}</h4>",
                    image_html(thumb_path, output_dir, str(roi.get("roi_id") or "roi")),
                    f"<p>Anomaly: {float(roi.get('anomaly_score') or 0.0):.3f}</p>",
                    f"<p>Patches: {int(roi.get('patch_count') or 0)}</p>",
                    f"<p>Issue hint: {html.escape(str((roi.get('feature_summary') or {}).get('patchiness_score') or 'n/a'))}</p>",
                    '</article>',
                ]
            )
        )
    return "<div class=\"roi-grid\">" + "".join(cards) + "</div>"


def build_case_card(row: Dict[str, str], review_row: Dict[str, object], output_root: Path, output_dir: Path) -> str:
    paths = ImageArtifactPaths(output_root, row["image_id"], row["image_name"])
    reasoning = read_json(paths.summary_path("vllm"), default={}) or {}
    contract = read_json(paths.vllm_dir / "leaf_roi_contract.json", default={}) or {}
    local_triage = reasoning.get("local_triage") or {}
    final_assessment = reasoning.get("final_assessment") or {}
    gpt54 = reasoning.get("gpt54_escalation") or {}
    qc_panel_path = str(reasoning.get("qc_panel_path") or "")
    review_reasons = str(review_row.get("review_reasons") or "")
    uncertainty = list(final_assessment.get("uncertainty_notes") or local_triage.get("uncertainty_notes") or [])
    summary_text = str(final_assessment.get("diagnostic_summary") or local_triage.get("summary") or "Review recommended.")
    badges = [risk_badge(str(final_assessment.get("overall_risk") or local_triage.get("overall_risk") or "review_recommended"))]
    if bool(gpt54.get("requested")):
        badges.append('<span class="badge warn">GPT-5.4 escalated</span>')
    if bool(gpt54.get("called")):
        badges.append('<span class="badge">GPT-5.4 completed</span>')
    if str(review_reasons):
        for reason in review_reasons.split("|")[:4]:
            badges.append(f'<span class="badge warn">{html.escape(reason)}</span>')
    uncertainty_html = "".join(f"<li>{html.escape(str(item))}</li>" for item in uncertainty[:5]) or "<li>No additional uncertainty notes.</li>"
    sources = list(gpt54.get("sources") or [])
    sources_html = "".join(f'<li><a href="{html.escape(url)}">{html.escape(url)}</a></li>' for url in sources[:5]) or "<li>No web sources recorded.</li>"
    return "".join(
        [
            '<section class="case-card">',
            '<div class="case-header">',
            f"<h2>{html.escape(row['image_id'])}</h2>",
            f'<div class="badges">{"".join(badges)}</div>',
            '</div>',
            '<div class="grid">',
            '<div class="panel">',
            image_html(qc_panel_path, output_dir, row["image_id"]),
            f'<p class="meta">Panel: {html.escape(relpath(qc_panel_path, output_dir) if qc_panel_path else "not available")}</p>',
            '</div>',
            '<div class="summary">',
            '<h3>Leaf Assessment</h3>',
            f"<p>{html.escape(summary_text)}</p>",
            '<h3>Uncertainty</h3>',
            f"<ul>{uncertainty_html}</ul>",
            '<h3>Web Sources</h3>',
            f"<ul>{sources_html}</ul>",
            '<h3>ROI Overview</h3>',
            roi_cards(contract, output_dir),
            '</div>',
            '</div>',
            '</section>',
        ]
    )


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [normalize_manifest_row(row) for row in read_manifest_rows(args.manifest_csv)]
    selected_rows = select_manifest_rows(rows, batch_id=args.batch_id, image_id_filter=args.image_id_filter, limit=args.limit)
    selected_by_id = {row["image_id"]: row for row in selected_rows}
    review_rows = read_jsonl(args.review_queue_jsonl)
    if review_rows:
        ordered_pairs = [(selected_by_id.get(str(review_row.get("image_id") or "")), review_row) for review_row in review_rows]
        ordered_pairs = [(row, review_row) for row, review_row in ordered_pairs if row]
    else:
        ordered_pairs = [(row, {}) for row in selected_rows]

    case_cards = [build_case_card(row, review_row, args.output_root, args.output_dir) for row, review_row in ordered_pairs]
    html_doc = "".join(
        [
            "<!doctype html><html><head><meta charset=\"utf-8\" />",
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />",
            "<title>Leaf Review UI</title>",
            f"<style>{CSS}</style>",
            "</head><body>",
            "<header><h1>Leaf Review UI</h1><p>Static visual viewer for leaf ROI triage and selective GPT-5.4 escalation.</p></header>",
            f"<main>{''.join(case_cards) or '<p>No cases matched the current filters.</p>'}</main>",
            "</body></html>",
        ]
    )
    index_path = args.output_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    write_json(
        args.output_dir / "leaf_ui_manifest.json",
        {
            "case_count": len(case_cards),
            "index_html": str(index_path),
            "review_queue_jsonl": str(args.review_queue_jsonl) if args.review_queue_jsonl else "",
        },
    )
    print({"case_count": len(case_cards), "index_html": str(index_path)})


if __name__ == "__main__":
    main()
