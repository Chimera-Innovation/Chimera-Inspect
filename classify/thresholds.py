"""Confidence gating for deciding which regions reach LLaVA."""

from __future__ import annotations

from dataclasses import dataclass

from level_c_app.api.schemas import Prediction


@dataclass
class FlagDecision:
    """Decision output for LLaVA gating."""

    flagged: bool
    priority_score: float


def should_flag_region(
    crop_prediction: Prediction,
    symptom_prediction: Prediction,
    mask_quality: float,
    min_crop_confidence_for_flag: float,
    min_symptom_confidence_for_flag: float,
    min_mask_quality_for_flag: float,
) -> FlagDecision:
    """Decide whether a region should be considered for LLaVA."""

    crop_ok = crop_prediction.confidence >= min_crop_confidence_for_flag
    symptom_ok = symptom_prediction.confidence >= min_symptom_confidence_for_flag
    mask_ok = mask_quality >= min_mask_quality_for_flag
    flagged = bool(crop_ok and symptom_ok and mask_ok and symptom_prediction.label != "healthy")
    priority_score = float(
        0.35 * crop_prediction.confidence
        + 0.45 * symptom_prediction.confidence
        + 0.20 * mask_quality
    )
    return FlagDecision(flagged=flagged, priority_score=priority_score)
