"""
Contrastive Route Comparator (Objective 4)
Compares the selected optimal route against alternative candidate routes from Objective 3.
Calculates metric differentials and synthesizes data-grounded trade-off statements.
"""

from typing import Dict, Any, List
from pydantic import BaseModel


class RouteContrast(BaseModel):
    """Encapsulates comparative metrics between the selected route and an alternative route."""
    alternative_route_id: str
    alternative_path: str
    alternative_composite_cost: float
    selected_composite_cost: float
    cost_difference: float

    # Metric differentials: (Selected - Alternative)
    delta_travel_time: float
    pct_travel_time_diff: float
    delta_congestion: float
    pct_congestion_diff: float
    delta_waiting_time: float
    pct_waiting_time_diff: float
    delta_kg_score: float
    pct_kg_score_diff: float

    comparative_summary: str


class ContrastiveComparator:
    """
    Compares selected route against candidate alternatives using actual Objective 3 values.
    """

    def compare_routes(
        self,
        selected_route: Dict[str, Any],
        candidate_routes: List[Dict[str, Any]],
    ) -> List[RouteContrast]:
        """
        Generates pairwise comparative trade-offs between the selected route
        and all alternative candidate routes.
        """
        comparisons = []
        sel_id = selected_route["route_id"]
        sel_cost = float(selected_route["composite_cost"])
        sel_time = float(selected_route["raw_travel_time"])
        sel_cong = float(selected_route["raw_congestion"])
        sel_wait = float(selected_route["raw_waiting_time"])
        sel_kg = float(selected_route["raw_kg_score"])

        for alt in candidate_routes:
            alt_id = alt["route_id"]
            if alt_id == sel_id:
                continue

            alt_cost = float(alt["composite_cost"])
            alt_time = float(alt["raw_travel_time"])
            alt_cong = float(alt["raw_congestion"])
            alt_wait = float(alt["raw_waiting_time"])
            alt_kg = float(alt["raw_kg_score"])

            d_cost = round(sel_cost - alt_cost, 4)
            d_time = round(sel_time - alt_time, 2)
            d_cong = round(sel_cong - alt_cong, 4)
            d_wait = round(sel_wait - alt_wait, 2)
            d_kg = round(sel_kg - alt_kg, 2)

            pct_time = round((d_time / max(alt_time, 1e-4)) * 100.0, 1)
            pct_cong = round((d_cong / max(alt_cong, 1e-4)) * 100.0, 1)
            pct_wait = round((d_wait / max(alt_wait, 1e-4)) * 100.0, 1)
            pct_kg = round((d_kg / max(alt_kg, 1e-4)) * 100.0, 1)

            # Synthesize data-driven trade-off summary
            alt_path_str = " -> ".join(alt.get("junctions", alt.get("edges", [])))
            summary_clauses = []

            # Cost advantage
            summary_clauses.append(
                f"{sel_id} achieves a lower composite cost ({sel_cost:.3f} vs {alt_cost:.3f}, a {abs(d_cost):.3f} advantage)."
            )

            # Travel time contrast
            if d_time < 0:
                summary_clauses.append(f"It saves {abs(d_time):.1f}s in travel time ({abs(pct_time):.1f}% faster).")
            elif d_time > 0:
                summary_clauses.append(
                    f"Although {alt_id} has a shorter raw travel time of {alt_time:.2f}s (by {abs(d_time):.2f}s), {sel_id} achieves a lower composite cost ({sel_cost:.4f} vs {alt_cost:.4f}) by balancing congestion, waiting delay, and KG risk."
                )

            # Waiting time advantage
            if d_wait < 0:
                summary_clauses.append(f"It avoids {abs(d_wait):.1f}s of intersection queue delay ({abs(pct_wait):.1f}% less waiting).")

            # Congestion advantage
            if d_cong < 0:
                summary_clauses.append(f"It exhibits lower congestion index ({sel_cong:.3f} vs {alt_cong:.3f}).")

            # KG situational score advantage
            if d_kg < 0:
                summary_clauses.append(f"It incurs a lower Knowledge Graph situational risk score ({sel_kg:.1f} vs {alt_kg:.1f}).")

            comparative_text = " ".join(summary_clauses)

            comparisons.append(
                RouteContrast(
                    alternative_route_id=alt_id,
                    alternative_path=alt_path_str,
                    alternative_composite_cost=alt_cost,
                    selected_composite_cost=sel_cost,
                    cost_difference=d_cost,
                    delta_travel_time=d_time,
                    pct_travel_time_diff=pct_time,
                    delta_congestion=d_cong,
                    pct_congestion_diff=pct_cong,
                    delta_waiting_time=d_wait,
                    pct_waiting_time_diff=pct_wait,
                    delta_kg_score=d_kg,
                    pct_kg_score_diff=pct_kg,
                    comparative_summary=comparative_text,
                )
            )

        # Sort comparisons by alternative rank/cost
        comparisons.sort(key=lambda x: x.alternative_composite_cost)
        return comparisons
