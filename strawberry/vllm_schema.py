#!/usr/bin/env python3
"""Schema helpers for structured case-level vLLM outputs."""
from __future__ import annotations
from typing import Any, Dict, List, Tuple
ALLOWED_RISKS = {'low', 'medium', 'high', 'review_recommended'}
BANNED_DEFINITIVE_TERMS = ['definitive diagnosis', 'confirmed disease', 'certainly infected', 'definitely disease']

def default_case_response(image_id: str) -> Dict[str, Any]:
    return {'image_id': image_id, 'leaf_assessment': [], 'fruit_assessment': [], 'overall_risk': 'review_recommended', 'recommended_action': 'Review recommended.', 'uncertainty_notes': ['No live response available.']}

def _normalize_items(items: Any, keys: List[str]) -> List[Dict[str, Any]]:
    out = []
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, dict):
            out.append({k: item.get(k) for k in keys})
    return out

def validate_case_response(payload: Any, image_id: str) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    if not isinstance(payload, dict):
        return default_case_response(image_id), ['response_not_dict']
    normalized = default_case_response(image_id)
    normalized['image_id'] = str(payload.get('image_id') or image_id)
    normalized['leaf_assessment'] = _normalize_items(payload.get('leaf_assessment'), ['roi_id','possible_issue','evidence_summary','anomaly_score','review_recommended'])
    normalized['fruit_assessment'] = _normalize_items(payload.get('fruit_assessment'), ['roi_id','class_name','confidence','evidence_summary','review_recommended'])
    risk = str(payload.get('overall_risk') or 'review_recommended')
    if risk not in ALLOWED_RISKS:
        errors.append('invalid_overall_risk')
        risk = 'review_recommended'
    normalized['overall_risk'] = risk
    normalized['recommended_action'] = str(payload.get('recommended_action') or 'Review recommended.')
    uncertainty = payload.get('uncertainty_notes')
    normalized['uncertainty_notes'] = [str(x) for x in uncertainty] if isinstance(uncertainty, list) else ([str(uncertainty)] if uncertainty else [])
    text_blob = ' '.join([normalized['recommended_action'], ' '.join(normalized['uncertainty_notes']), ' '.join(str(x.get('possible_issue') or '') for x in normalized['leaf_assessment'])]).lower()
    for term in BANNED_DEFINITIVE_TERMS:
        if term in text_blob:
            errors.append('contains_definitive_language')
            break
    return normalized, errors
