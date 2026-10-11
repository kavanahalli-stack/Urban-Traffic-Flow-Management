"""
Multi-Objective Cost and Normalization Functions (Objective 3)
Formulates the mathematical scoring across:
1. Travel Time (T)
2. Congestion Index (C)
3. Waiting Time (W)
4. Knowledge Graph Information Score (KG)
"""

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
import numpy as np


class RoutingWeights(BaseModel):
    """
    Configurable weights for the multi-objective optimization criteria.
    Weights must sum to 1.0 and be non-negative.
    """
    w_travel_time: float = Field(default=0.35, ge=0.0, le=1.0)
    w_congestion: float = Field(default=0.25, ge=0.0, le=1.0)
    w_waiting_time: float = Field(default=0.20, ge=0.0, le=1.0)
    w_kg_penalty: float = Field(default=0.20, ge=0.0, le=1.0)

    def validate_weights(self):
        total = self.w_travel_time + self.w_congestion + self.w_waiting_time + self.w_kg_penalty
        if not np.isclose(total, 1.0, atol=1e-3):
            raise ValueError(f"Routing weights must sum to 1.0, current sum: {total:.4f}")


class RouteMetrics(BaseModel):
    """Raw and normalized multi-objective metrics for a candidate route."""
    route_id: str
    edges: List[str]
    junctions: List[str]

    # Raw criteria values
    raw_travel_time: float = 0.0     # Total predicted/observed travel time (seconds)
    raw_congestion: float = 0.0      # Average congestion index [0, 1]
    raw_waiting_time: float = 0.0    # Accumulated intersection waiting time (seconds)
    raw_kg_score: float = 0.0        # Knowledge Graph situational risk score

    # Normalized criteria values [0, 1]
    norm_travel_time: float = 0.0
    norm_congestion: float = 0.0
    norm_waiting_time: float = 0.0
    norm_kg_score: float = 0.0

    # Composite multi-objective cost score (lower is better)
    composite_cost: float = 0.0
    rank: int = 0
    is_selected: bool = False


def calculate_segment_congestion(occupancy: float, speed_ratio: float) -> float:
    """
    Computes a continuous congestion index for a road segment in [0, 1].
    Combines occupancy ratio and speed deficit.
    """
    norm_occ = min(1.0, max(0.0, occupancy / 100.0))
    speed_deficit = min(1.0, max(0.0, 1.0 - speed_ratio))
    return 0.5 * norm_occ + 0.5 * speed_deficit


def calculate_segment_kg_penalty(
    congestion_level: str,
    temporal_trend: str,
    queue_length: int,
) -> float:
    """
    Computes situational risk penalty derived directly from Dynamic Knowledge Graph attributes:
    - Congestion Level: FREE_FLOW=0, MODERATE=1.0, HEAVY=2.5, BOTTLENECK=5.0
    - Temporal Trend: IMPROVING=-0.5, STABLE=0.0, WORSENING=2.0
    - Local queue severity: 0.2 per queued vehicle
    """
    severity_map = {
        "FREE_FLOW": 0.0,
        "MODERATE": 1.0,
        "HEAVY": 2.5,
        "BOTTLENECK": 5.0,
    }
    trend_map = {
        "IMPROVING": -0.5,
        "STABLE": 0.0,
        "WORSENING": 2.0,
    }

    base_sev = severity_map.get(congestion_level.upper(), 0.0)
    trend_pen = trend_map.get(temporal_trend.upper(), 0.0)
    queue_pen = max(0, queue_length) * 0.2

    return max(0.0, base_sev + trend_pen + queue_pen)


def normalize_criteria(values: List[float]) -> List[float]:
    """
    Min-Max normalization of a list of raw criteria values into [0.0, 1.0].
    If all values are identical, assigns 0.5 to indicate equal footing.
    """
    if not values:
        return []
    
    val_min = min(values)
    val_max = max(values)
    span = val_max - val_min

    if span < 1e-6:
        # All candidate routes are equivalent for this metric
        return [0.5 for _ in values]

    return [(v - val_min) / span for v in values]


def compute_composite_score(
    norm_time: float,
    norm_cong: float,
    norm_wait: float,
    norm_kg: float,
    weights: RoutingWeights,
) -> float:
    """
    Computes the scalarized multi-objective objective cost:
    J(R) = w_T * T_norm + w_C * C_norm + w_W * W_norm + w_KG * KG_norm
    """
    return (
        weights.w_travel_time * norm_time
        + weights.w_congestion * norm_cong
        + weights.w_waiting_time * norm_wait
        + weights.w_kg_penalty * norm_kg
    )
