"""
Factor Contribution Analyzer (Objective 4)
Computes the quantitative contribution of each optimization criterion to the final route decision:
1. Travel Time
2. Congestion
3. Waiting Time
4. Knowledge Graph Score
Traceable directly to the Objective 3 composite cost function.
"""

from typing import Dict, Any, List
import numpy as np
from pydantic import BaseModel


class FactorContribution(BaseModel):
    """Container for factor-wise contribution to the route's composite cost."""
    criterion: str
    weight: float
    raw_value: float
    norm_value: float
    weighted_contribution: float
    percentage_contribution: float


class FactorAnalyzer:
    """
    Analyzes and decomposes the multi-objective decision of the selected route.
    """

    def __init__(self, weights: Dict[str, float]):
        self.w_time = float(weights.get("w_travel_time", 0.35))
        self.w_cong = float(weights.get("w_congestion", 0.25))
        self.w_wait = float(weights.get("w_waiting_time", 0.20))
        self.w_kg = float(weights.get("w_kg_penalty", 0.20))

    def analyze_contributions(self, route_data: Dict[str, Any]) -> Dict[str, FactorContribution]:
        """
        Decomposes the route's composite cost into the 4 constituent factor contributions.
        Weighted contribution: C_i = w_i * norm_value_i
        Composite cost = sum(C_i)
        """
        norm_t = float(route_data.get("norm_travel_time", 0.0))
        norm_c = float(route_data.get("norm_congestion", 0.0))
        norm_w = float(route_data.get("norm_waiting_time", 0.0))
        norm_kg = float(route_data.get("norm_kg_score", 0.0))

        raw_t = float(route_data.get("raw_travel_time", 0.0))
        raw_c = float(route_data.get("raw_congestion", 0.0))
        raw_w = float(route_data.get("raw_waiting_time", 0.0))
        raw_kg = float(route_data.get("raw_kg_score", 0.0))

        c_time = round(self.w_time * norm_t, 5)
        c_cong = round(self.w_cong * norm_c, 5)
        c_wait = round(self.w_wait * norm_w, 5)
        c_kg = round(self.w_kg * norm_kg, 5)

        total_cost = c_time + c_cong + c_wait + c_kg
        safe_total = max(total_cost, 1e-6)

        pct_time = round((c_time / safe_total) * 100.0, 2)
        pct_cong = round((c_cong / safe_total) * 100.0, 2)
        pct_wait = round((c_wait / safe_total) * 100.0, 2)
        pct_kg = round((c_kg / safe_total) * 100.0, 2)

        return {
            "travel_time": FactorContribution(
                criterion="Travel Time",
                weight=self.w_time,
                raw_value=raw_t,
                norm_value=norm_t,
                weighted_contribution=c_time,
                percentage_contribution=pct_time,
            ),
            "congestion": FactorContribution(
                criterion="Congestion",
                weight=self.w_cong,
                raw_value=raw_c,
                norm_value=norm_c,
                weighted_contribution=c_cong,
                percentage_contribution=pct_cong,
            ),
            "waiting_time": FactorContribution(
                criterion="Waiting Time",
                weight=self.w_wait,
                raw_value=raw_w,
                norm_value=norm_w,
                weighted_contribution=c_wait,
                percentage_contribution=pct_wait,
            ),
            "knowledge_graph": FactorContribution(
                criterion="Knowledge Graph",
                weight=self.w_kg,
                raw_value=raw_kg,
                norm_value=norm_kg,
                weighted_contribution=c_kg,
                percentage_contribution=pct_kg,
            ),
        }
