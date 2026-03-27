"""Ranking for accepted segmentation regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from level_c_app.segment.mask_filter import AcceptedRegion


@dataclass
class RankedRegion:
    """Accepted region plus rank score."""

    region: AcceptedRegion
    rank_score: float


def _compute_rank_score(region: AcceptedRegion) -> float:
    area_bonus = min(region.area_ratio * 8.0, 1.0)
    return float(
        0.45 * region.mask_quality
        + 0.25 * region.vegetation_score
        + 0.20 * region.shape_score
        + 0.10 * area_bonus
    )


def rank_regions(
    regions: List[AcceptedRegion],
    max_regions_after_filter: int,
    min_region_rank_score: float,
) -> List[RankedRegion]:
    """Rank filtered regions and keep the top N above threshold."""

    ranked = [
        RankedRegion(region=region, rank_score=_compute_rank_score(region))
        for region in regions
    ]
    ranked = [item for item in ranked if item.rank_score >= min_region_rank_score]
    ranked.sort(key=lambda item: item.rank_score, reverse=True)
    return ranked[:max_regions_after_filter]
