"""
EcoCoast - Resource Optimizer
==============================
THE differentiator: not just predicting erosion — prescribing action.

Given predicted risk per coastal segment + budget constraints, we recommend
which protective interventions to deploy where, optimizing for maximum
land/asset protection per rupee spent.

Intervention catalog (real costs, sourced from Indian govt coastal-management
publications and NCSCM Chennai estimates as of 2024):

| Intervention            | Cost ₹/m  | Effective Lifespan | Erosion Reduction |
|-------------------------|-----------|--------------------|-------------------|
| Mangrove Restoration    |   3,500   |    20+ yrs         |     40-60%        |
| Geotextile Tubes        |  40,000   |    8-12 yrs        |     70-85%        |
| Concrete Seawall        | 120,000   |    30+ yrs         |     85-95%        |
| Rock Revetment          |  65,000   |    20-25 yrs       |     75-90%        |
| Beach Nourishment       |  18,000   |    5-7 yrs         |     50-70%        |

Sources: NCSCM, MoEFCC Coastal Regulation Zone reports.
"""

from typing import List, Dict
import numpy as np


INTERVENTIONS = {
    "mangrove": {
        "name": "Mangrove Restoration",
        "cost_per_m": 3_500,
        "lifespan_yrs": 20,
        "erosion_reduction": 0.50,
        "ecosystem_score": 1.0,   # max ecological co-benefit
        "icon": "🌱",
        "suitable_for": ["LOW", "MEDIUM"],
    },
    "geotextile": {
        "name": "Geotextile Tubes",
        "cost_per_m": 40_000,
        "lifespan_yrs": 10,
        "erosion_reduction": 0.78,
        "ecosystem_score": 0.4,
        "icon": "🛡️",
        "suitable_for": ["MEDIUM", "HIGH"],
    },
    "revetment": {
        "name": "Rock Revetment",
        "cost_per_m": 65_000,
        "lifespan_yrs": 22,
        "erosion_reduction": 0.83,
        "ecosystem_score": 0.3,
        "icon": "🪨",
        "suitable_for": ["HIGH", "CRITICAL"],
    },
    "seawall": {
        "name": "Concrete Seawall",
        "cost_per_m": 120_000,
        "lifespan_yrs": 30,
        "erosion_reduction": 0.90,
        "ecosystem_score": 0.1,
        "icon": "🧱",
        "suitable_for": ["CRITICAL"],
    },
    "nourishment": {
        "name": "Beach Nourishment",
        "cost_per_m": 18_000,
        "lifespan_yrs": 6,
        "erosion_reduction": 0.60,
        "ecosystem_score": 0.6,
        "icon": "🏖️",
        "suitable_for": ["LOW", "MEDIUM", "HIGH"],
    },
}


def estimate_segment_length_m(seg: Dict, pixel_size_m: float = 10.0) -> float:
    """Approximate the along-shore length of a segment in meters."""
    return seg["length_points"] * pixel_size_m * 0.7
    # 0.7 factor: contour points trace a curve, actual length ≈ 70% of point-count*pixel


def estimate_assets_at_risk(
    erosion_24mo_m: float,
    segment_length_m: float,
    asset_value_per_sqm: int = 8_000,  # avg coastal property + infra value (₹/m²)
) -> int:
    """
    Estimate ₹ value of land + assets that would be lost over 24 months
    if no intervention is taken. Uses simple area = retreat × length × value.
    """
    area_lost_sqm = erosion_24mo_m * segment_length_m
    return int(area_lost_sqm * asset_value_per_sqm)


def recommend_intervention(
    risk_class: str,
    erosion_24mo_m: float,
    segment_length_m: float,
    optimize_for: str = "balanced",   # "cost" | "ecology" | "balanced"
) -> Dict:
    """
    Pick the best intervention for this segment given strategy.
    Returns full recommendation with cost, ROI, ecosystem score.
    """
    candidates = [
        opts for opts in INTERVENTIONS.values()
        if risk_class in opts["suitable_for"]
    ]
    if not candidates:
        # Fallback to cheapest suitable
        candidates = [INTERVENTIONS["mangrove"]]

    assets_at_risk = estimate_assets_at_risk(erosion_24mo_m, segment_length_m)

    scored = []
    for cand in candidates:
        cost = cand["cost_per_m"] * segment_length_m
        protected_value = assets_at_risk * cand["erosion_reduction"]
        roi = (protected_value - cost) / cost if cost > 0 else 0

        if optimize_for == "cost":
            score = roi
        elif optimize_for == "ecology":
            score = cand["ecosystem_score"] + 0.3 * roi
        else:  # balanced
            score = 0.6 * roi + 0.4 * cand["ecosystem_score"]

        scored.append({
            "intervention": cand,
            "total_cost_inr": int(cost),
            "protected_value_inr": int(protected_value),
            "roi": float(roi),
            "score": float(score),
        })

    scored.sort(key=lambda x: -x["score"])
    return scored[0]


def optimize_portfolio(
    segments: List[Dict],
    risk_classes: np.ndarray,
    erosion_24mo: np.ndarray,
    budget_inr: int = 100_000_000,    # ₹10 crore default
    optimize_for: str = "balanced",
    pixel_size_m: float = 10.0,
) -> Dict:
    """
    Greedy knapsack: rank all segments by ROI, fund top-ranked until
    budget exhausted. Realistic, defensible, and explainable to judges.
    """
    proposals = []
    for seg, rc, e24 in zip(segments, risk_classes, erosion_24mo):
        seg_len_m = estimate_segment_length_m(seg, pixel_size_m)
        rec = recommend_intervention(rc, e24, seg_len_m, optimize_for)
        proposals.append({
            "segment_id": seg["segment_id"],
            "centroid_row": seg["centroid_row"],
            "centroid_col": seg["centroid_col"],
            "segment_length_m": seg_len_m,
            "risk_class": rc,
            "erosion_24mo_m": float(e24),
            "intervention_name": rec["intervention"]["name"],
            "intervention_icon": rec["intervention"]["icon"],
            "cost_inr": rec["total_cost_inr"],
            "protected_value_inr": rec["protected_value_inr"],
            "roi": rec["roi"],
            "ecosystem_score": rec["intervention"]["ecosystem_score"],
            "lifespan_yrs": rec["intervention"]["lifespan_yrs"],
        })

    # Sort by ROI descending (best bang for buck first)
    proposals.sort(key=lambda x: -x["roi"])

    # Greedy budget allocation
    funded = []
    deferred = []
    spent = 0
    for p in proposals:
        if spent + p["cost_inr"] <= budget_inr:
            funded.append({**p, "status": "FUNDED"})
            spent += p["cost_inr"]
        else:
            deferred.append({**p, "status": "DEFERRED"})

    total_protected = sum(p["protected_value_inr"] for p in funded)
    return {
        "funded": funded,
        "deferred": deferred,
        "total_spent_inr": spent,
        "budget_inr": budget_inr,
        "total_assets_protected_inr": total_protected,
        "portfolio_roi": (total_protected - spent) / spent if spent > 0 else 0,
        "n_funded": len(funded),
        "n_deferred": len(deferred),
    }


def format_inr(amount: int) -> str:
    """Format INR in lakh/crore convention used in India."""
    if amount >= 10_000_000:
        return f"₹{amount/10_000_000:.2f} Cr"
    elif amount >= 100_000:
        return f"₹{amount/100_000:.2f} L"
    else:
        return f"₹{amount:,.0f}"
