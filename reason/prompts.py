"""Prompt templates for LLaVA reasoning."""

from __future__ import annotations


def build_llava_prompt(crop_label: str, symptom_label: str) -> str:
    """Return a strict JSON-only prompt for region reasoning."""

    return f"""
You are inspecting a crop region image from an agricultural UAV descent workflow.

Return only valid JSON with this exact shape:
{{
  "visual_summary": "short evidence-based summary of what is visibly present",
  "issue_categories": ["category_1", "category_2"]
}}

Rules:
- Describe only visible evidence.
- Suggest possible issue categories, not definitive diagnosis.
- Do not mention certainty beyond what is visually supported.
- Do not include markdown, prose outside JSON, or extra keys.
- Crop hint: {crop_label}
- Upstream symptom bucket: {symptom_label}
""".strip()
