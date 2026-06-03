#!/usr/bin/env python3
"""Schema helpers for local leaf triage and selective GPT-5.4 escalation."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

ALLOWED_RISKS = {"low", "medium", "high", "review_recommended"}
ALLOWED_ROI_STATUSES = {"normal", "watch", "anomalous", "uncertain"}
BANNED_DEFINITIVE_TERMS = [
    "definitive diagnosis",
    "confirmed disease",
    "certainly infected",
    "definitely disease",
]


def _allowed_roi_ids(roi_ids: Iterable[str] | None) -> set[str]:
    return {str(roi_id) for roi_id in (roi_ids or []) if str(roi_id).strip()}


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def local_leaf_triage_json_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "image_id",
            "overall_risk",
            "triage_confidence",
            "needs_gpt54_escalation",
            "summary",
            "review_reasons",
            "roi_assessments",
            "uncertainty_notes",
        ],
        "properties": {
            "image_id": {"type": "string"},
            "overall_risk": {"type": "string", "enum": sorted(ALLOWED_RISKS)},
            "triage_confidence": {"type": "number"},
            "needs_gpt54_escalation": {"type": "boolean"},
            "summary": {"type": "string"},
            "review_reasons": {"type": "array", "items": {"type": "string"}},
            "roi_assessments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "roi_id",
                        "status",
                        "confidence",
                        "possible_issue",
                        "evidence_summary",
                        "review_recommended",
                    ],
                    "properties": {
                        "roi_id": {"type": "string"},
                        "status": {"type": "string", "enum": sorted(ALLOWED_ROI_STATUSES)},
                        "confidence": {"type": "number"},
                        "possible_issue": {"type": "string"},
                        "evidence_summary": {"type": "string"},
                        "review_recommended": {"type": "boolean"},
                    },
                },
            },
            "uncertainty_notes": {"type": "array", "items": {"type": "string"}},
        },
    }


def gpt54_leaf_json_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "image_id",
            "overall_risk",
            "diagnostic_summary",
            "candidate_stressors",
            "internet_lookup_used",
            "roi_assessments",
            "recommended_action",
            "uncertainty_notes",
        ],
        "properties": {
            "image_id": {"type": "string"},
            "overall_risk": {"type": "string", "enum": sorted(ALLOWED_RISKS)},
            "diagnostic_summary": {"type": "string"},
            "candidate_stressors": {"type": "array", "items": {"type": "string"}},
            "internet_lookup_used": {"type": "boolean"},
            "roi_assessments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "roi_id",
                        "status",
                        "confidence",
                        "possible_issue",
                        "evidence_summary",
                        "review_recommended",
                    ],
                    "properties": {
                        "roi_id": {"type": "string"},
                        "status": {"type": "string", "enum": sorted(ALLOWED_ROI_STATUSES)},
                        "confidence": {"type": "number"},
                        "possible_issue": {"type": "string"},
                        "evidence_summary": {"type": "string"},
                        "review_recommended": {"type": "boolean"},
                    },
                },
            },
            "recommended_action": {"type": "string"},
            "uncertainty_notes": {"type": "array", "items": {"type": "string"}},
        },
    }


def default_local_leaf_triage(image_id: str) -> Dict[str, Any]:
    return {
        "image_id": image_id,
        "overall_risk": "review_recommended",
        "triage_confidence": 0.0,
        "needs_gpt54_escalation": True,
        "summary": "No live local triage response available.",
        "review_reasons": ["local_vlm_unavailable"],
        "roi_assessments": [],
        "uncertainty_notes": ["No live local response available."],
    }


def default_gpt54_leaf_response(image_id: str) -> Dict[str, Any]:
    return {
        "image_id": image_id,
        "overall_risk": "review_recommended",
        "diagnostic_summary": "No live GPT-5.4 escalation response available.",
        "candidate_stressors": ["insufficient_evidence"],
        "internet_lookup_used": False,
        "roi_assessments": [],
        "recommended_action": "Review recommended.",
        "uncertainty_notes": ["No live GPT-5.4 response available."],
    }


def _normalize_roi_assessments(payload: Any, allowed_ids: set[str], errors: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(payload, list):
        errors.append("roi_assessments_not_list")
        return out
    for item in payload:
        if not isinstance(item, dict):
            errors.append("roi_assessment_not_dict")
            continue
        roi_id = str(item.get("roi_id") or "").strip()
        if allowed_ids and roi_id not in allowed_ids:
            errors.append(f"unknown_roi_id:{roi_id}")
            continue
        status = str(item.get("status") or "uncertain")
        if status not in ALLOWED_ROI_STATUSES:
            errors.append(f"invalid_roi_status:{status}")
            status = "uncertain"
        out.append(
            {
                "roi_id": roi_id,
                "status": status,
                "confidence": max(0.0, min(1.0, _coerce_float(item.get("confidence"), 0.0))),
                "possible_issue": str(item.get("possible_issue") or ""),
                "evidence_summary": str(item.get("evidence_summary") or ""),
                "review_recommended": _coerce_bool(item.get("review_recommended")),
            }
        )
    return out


def _contains_banned_definitive_terms(text_parts: Iterable[str]) -> bool:
    text_blob = " ".join(part for part in text_parts if part).lower()
    return any(term in text_blob for term in BANNED_DEFINITIVE_TERMS)


def validate_local_leaf_triage(payload: Any, image_id: str, roi_ids: Iterable[str] | None = None) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    if not isinstance(payload, dict):
        return default_local_leaf_triage(image_id), ["response_not_dict"]
    allowed_ids = _allowed_roi_ids(roi_ids)
    normalized = default_local_leaf_triage(image_id)
    normalized["image_id"] = str(payload.get("image_id") or image_id)
    risk = str(payload.get("overall_risk") or "review_recommended")
    if risk not in ALLOWED_RISKS:
        errors.append("invalid_overall_risk")
        risk = "review_recommended"
    normalized["overall_risk"] = risk
    normalized["triage_confidence"] = max(0.0, min(1.0, _coerce_float(payload.get("triage_confidence"), 0.0)))
    normalized["needs_gpt54_escalation"] = _coerce_bool(payload.get("needs_gpt54_escalation"))
    normalized["summary"] = str(payload.get("summary") or normalized["summary"])
    review_reasons = payload.get("review_reasons")
    normalized["review_reasons"] = [str(item) for item in review_reasons] if isinstance(review_reasons, list) else list(normalized["review_reasons"])
    normalized["roi_assessments"] = _normalize_roi_assessments(payload.get("roi_assessments"), allowed_ids, errors)
    if "roi_assessments_not_list" in errors:
        # Degrade gracefully instead of failing the entire case.
        normalized["roi_assessments"] = []
    uncertainty = payload.get("uncertainty_notes")
    normalized["uncertainty_notes"] = [str(item) for item in uncertainty] if isinstance(uncertainty, list) else list(normalized["uncertainty_notes"])
    if _contains_banned_definitive_terms([normalized["summary"], *normalized["uncertainty_notes"]]):
        errors.append("contains_definitive_language")
    return normalized, errors


def validate_gpt54_leaf_response(payload: Any, image_id: str, roi_ids: Iterable[str] | None = None) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    if not isinstance(payload, dict):
        return default_gpt54_leaf_response(image_id), ["response_not_dict"]
    allowed_ids = _allowed_roi_ids(roi_ids)
    normalized = default_gpt54_leaf_response(image_id)
    normalized["image_id"] = str(payload.get("image_id") or image_id)
    risk = str(payload.get("overall_risk") or "review_recommended")
    if risk not in ALLOWED_RISKS:
        errors.append("invalid_overall_risk")
        risk = "review_recommended"
    normalized["overall_risk"] = risk
    normalized["diagnostic_summary"] = str(payload.get("diagnostic_summary") or normalized["diagnostic_summary"])
    stressors = payload.get("candidate_stressors")
    normalized["candidate_stressors"] = [str(item) for item in stressors] if isinstance(stressors, list) else list(normalized["candidate_stressors"])
    normalized["internet_lookup_used"] = _coerce_bool(payload.get("internet_lookup_used"))
    normalized["roi_assessments"] = _normalize_roi_assessments(payload.get("roi_assessments"), allowed_ids, errors)
    if "roi_assessments_not_list" in errors:
        # Degrade gracefully instead of failing the entire case.
        normalized["roi_assessments"] = []
    uncertainty = payload.get("uncertainty_notes")
    normalized["uncertainty_notes"] = [str(item) for item in uncertainty] if isinstance(uncertainty, list) else list(normalized["uncertainty_notes"])
    if _contains_banned_definitive_terms([normalized["diagnostic_summary"], normalized["recommended_action"], *normalized["uncertainty_notes"]]):
        errors.append("contains_definitive_language")
    return normalized, errors


def default_case_response(image_id: str) -> Dict[str, Any]:
    """Legacy compatibility helper for older dry-run scripts."""

    return default_gpt54_leaf_response(image_id)


def validate_case_response(payload: Any, image_id: str) -> Tuple[Dict[str, Any], List[str]]:
    """Legacy compatibility helper for older case-summary scripts."""

    return validate_gpt54_leaf_response(payload, image_id)


