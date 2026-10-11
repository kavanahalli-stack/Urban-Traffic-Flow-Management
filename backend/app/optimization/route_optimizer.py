"""
Multi-Objective Route Optimizer (Objective 3)
Evaluates candidate routes across:
1. Travel Time (LSTM Predictions / DKG observations)
2. Congestion Index
3. Waiting Time
4. Knowledge Graph Situational Risk Score
Normalizes all criteria, calculates composite scores with configurable weights,
and selects the optimal route.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import networkx as nx

from backend.app.knowledge_graph.dynamic_kg import DynamicKnowledgeGraph
from .cost_functions import (
    RoutingWeights,
    RouteMetrics,
    calculate_segment_congestion,
    calculate_segment_kg_penalty,
    normalize_criteria,
    compute_composite_score,
)
from .candidate_generator import CandidateRouteGenerator


class MultiObjectiveRouteOptimizer:
    """
    Core engine for Objective 3.
    Balances travel time, congestion, waiting time, and Knowledge Graph information
    to identify the optimal route among competing alternatives.
    """

    def __init__(
        self,
        dkg: DynamicKnowledgeGraph,
        default_weights: Optional[RoutingWeights] = None,
        predicted_travel_times: Optional[Dict[str, float]] = None,
    ):
        self.dkg = dkg
        self.weights = default_weights or RoutingWeights()
        self.weights.validate_weights()
        self.predicted_travel_times = predicted_travel_times or {}

        # Initialize candidate route generator
        self.route_generator = CandidateRouteGenerator(
            dkg_graph=self.dkg.graph,
            road_segments=self.dkg.road_segments,
        )

    def set_weights(self, weights: RoutingWeights):
        """Updates the configurable multi-objective weights."""
        weights.validate_weights()
        self.weights = weights

    def update_predicted_travel_times(self, pred_times: Dict[str, float]):
        """Injects travel-time predictions from the Objective 2 Uncertainty-Aware LSTM."""
        self.predicted_travel_times.update(pred_times)

    def evaluate_candidate_routes(
        self,
        candidate_paths: List[Dict[str, Any]],
        weights: Optional[RoutingWeights] = None,
    ) -> List[RouteMetrics]:
        """
        Evaluates a set of candidate routes across the four objectives,
        normalizes the criteria, and computes composite optimization scores.
        """
        w = weights or self.weights
        w.validate_weights()

        if not candidate_paths:
            return []

        route_evaluations: List[RouteMetrics] = []

        # 1. Compute Raw Objective Metrics for Each Route
        for c in candidate_paths:
            rid = c["route_id"]
            edges = c["edges"]
            junctions = c["junctions"]

            total_travel_time = 0.0
            congestion_scores = []
            total_waiting_time = 0.0
            total_kg_score = 0.0

            # Evaluate each road segment along the route
            for eid in edges:
                rnode = self.dkg.road_segments.get(eid)
                if not rnode:
                    continue

                # Criteria 1: Travel Time (Use LSTM prediction if available, else DKG observed)
                if eid in self.predicted_travel_times:
                    t_time = float(self.predicted_travel_times[eid])
                else:
                    t_time = float(rnode.travel_time)
                total_travel_time += max(0.5, t_time)

                # Criteria 2: Congestion Index [0, 1]
                c_idx = calculate_segment_congestion(
                    occupancy=rnode.occupancy,
                    speed_ratio=rnode.speed_ratio,
                )
                congestion_scores.append(c_idx)

                # Criteria 3: Edge waiting time
                total_waiting_time += float(rnode.waiting_time)

                # Criteria 4: Knowledge Graph Situational Risk Penalty
                kg_pen = calculate_segment_kg_penalty(
                    congestion_level=rnode.congestion_level.value,
                    temporal_trend=rnode.temporal_trend.value,
                    queue_length=rnode.queue_length,
                )
                total_kg_score += kg_pen

            # Criteria 3 (cont): Add intermediate junction waiting times
            for jid in junctions[1:-1]:
                jnode = self.dkg.junctions.get(jid)
                if jnode:
                    total_waiting_time += float(jnode.total_waiting_time)
                    # Add junction queue penalty to KG score
                    if jnode.waiting_vehicles > 3:
                        total_kg_score += jnode.waiting_vehicles * 0.5

            avg_congestion = float(np.mean(congestion_scores)) if congestion_scores else 0.0

            route_evaluations.append(
                RouteMetrics(
                    route_id=rid,
                    edges=edges,
                    junctions=junctions,
                    raw_travel_time=round(total_travel_time, 2),
                    raw_congestion=round(avg_congestion, 4),
                    raw_waiting_time=round(total_waiting_time, 2),
                    raw_kg_score=round(total_kg_score, 2),
                )
            )

        # 2. Normalize Criteria Fairly across Candidates in [0, 1]
        raw_times = [r.raw_travel_time for r in route_evaluations]
        raw_congs = [r.raw_congestion for r in route_evaluations]
        raw_waits = [r.raw_waiting_time for r in route_evaluations]
        raw_kgs = [r.raw_kg_score for r in route_evaluations]

        norm_times = normalize_criteria(raw_times)
        norm_congs = normalize_criteria(raw_congs)
        norm_waits = normalize_criteria(raw_waits)
        norm_kgs = normalize_criteria(raw_kgs)

        for i, r in enumerate(route_evaluations):
            r.norm_travel_time = round(norm_times[i], 4)
            r.norm_congestion = round(norm_congs[i], 4)
            r.norm_waiting_time = round(norm_waits[i], 4)
            r.norm_kg_score = round(norm_kgs[i], 4)

            # 3. Compute Multi-Objective Cost Score
            score = compute_composite_score(
                norm_time=r.norm_travel_time,
                norm_cong=r.norm_congestion,
                norm_wait=r.norm_waiting_time,
                norm_kg=r.norm_kg_score,
                weights=w,
            )
            r.composite_cost = round(score, 4)

        # 4. Rank Candidates by Composite Cost (Lower is Better)
        route_evaluations.sort(key=lambda x: x.composite_cost)
        for rank_idx, r in enumerate(route_evaluations, start=1):
            r.rank = rank_idx
            r.is_selected = (rank_idx == 1)

        return route_evaluations

    def optimize_route(
        self,
        origin: str,
        destination: str,
        weights: Optional[RoutingWeights] = None,
        max_routes: int = 6,
    ) -> Dict[str, Any]:
        """
        Finds candidate paths between origin and destination, evaluates them,
        and returns the selected optimal route along with the full comparative evaluation.
        """
        candidates = self.route_generator.find_candidate_routes(
            origin=origin,
            destination=destination,
            max_routes=max_routes,
        )

        if not candidates:
            return {
                "origin": origin,
                "destination": destination,
                "candidate_count": 0,
                "candidates": [],
                "selected_route": None,
                "message": f"No viable paths found between {origin} and {destination}.",
            }

        w = weights or self.weights
        evaluated_routes = self.evaluate_candidate_routes(candidates, weights=w)
        selected_route = evaluated_routes[0] if evaluated_routes else None

        return {
            "origin": origin,
            "destination": destination,
            "weights_used": w.model_dump(),
            "candidate_count": len(evaluated_routes),
            "candidates": [r.model_dump() for r in evaluated_routes],
            "selected_route": selected_route.model_dump() if selected_route else None,
        }
