"""
Automated Test Suite for Objective 3: Multi-Objective Route Optimization
Tests metric normalization, weight validation, candidate route generation,
multi-objective cost calculation, ranking, and error handling.
"""

import os
import sys
import unittest
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.knowledge_graph.dynamic_kg import DynamicKnowledgeGraph
from backend.app.optimization.cost_functions import (
    RoutingWeights,
    calculate_segment_congestion,
    calculate_segment_kg_penalty,
    normalize_criteria,
    compute_composite_score,
)
from backend.app.optimization.candidate_generator import CandidateRouteGenerator
from backend.app.optimization.route_optimizer import MultiObjectiveRouteOptimizer


class TestObjective3(unittest.TestCase):
    """Unit and integration test cases for Objective 3."""

    @classmethod
    def setUpClass(cls):
        cls.net_file = os.path.join(BASE_DIR, "simulation", "network", "urban_network.net.xml")
        cls.dkg = DynamicKnowledgeGraph(cls.net_file)

    def test_01_metric_normalization(self):
        """Verifies Min-Max normalization within [0.0, 1.0] and edge cases."""
        raw_vals = [20.0, 50.0, 100.0]
        norm_vals = normalize_criteria(raw_vals)
        self.assertEqual(len(norm_vals), 3)
        self.assertAlmostEqual(norm_vals[0], 0.0)
        self.assertAlmostEqual(norm_vals[-1], 1.0)
        self.assertAlmostEqual(norm_vals[1], (50 - 20) / (100 - 20))

        # Identical values edge case
        identical = [42.0, 42.0, 42.0]
        norm_identical = normalize_criteria(identical)
        self.assertEqual(norm_identical, [0.5, 0.5, 0.5])

        # Empty list
        self.assertEqual(normalize_criteria([]), [])

    def test_02_weight_validation(self):
        """Verifies that configurable weights must sum to 1.0."""
        valid_w = RoutingWeights(w_travel_time=0.4, w_congestion=0.3, w_waiting_time=0.2, w_kg_penalty=0.1)
        valid_w.validate_weights()  # Should not raise

        invalid_w = RoutingWeights(w_travel_time=0.5, w_congestion=0.5, w_waiting_time=0.5, w_kg_penalty=0.5)
        with self.assertRaises(ValueError):
            invalid_w.validate_weights()

    def test_03_criteria_computation(self):
        """Verifies segment congestion and Knowledge Graph penalty logic."""
        # Free-flow: 0% occupancy, speed_ratio = 1.0
        c_free = calculate_segment_congestion(occupancy=0.0, speed_ratio=1.0)
        self.assertAlmostEqual(c_free, 0.0)

        # Bottleneck: 80% occupancy, speed_ratio = 0.2
        c_heavy = calculate_segment_congestion(occupancy=80.0, speed_ratio=0.2)
        self.assertGreater(c_heavy, c_free)
        self.assertLessEqual(c_heavy, 1.0)

        # Knowledge Graph penalty scaling
        pen_free = calculate_segment_kg_penalty("FREE_FLOW", "STABLE", queue_length=0)
        pen_bottle = calculate_segment_kg_penalty("BOTTLENECK", "WORSENING", queue_length=5)
        self.assertGreater(pen_bottle, pen_free)

    def test_04_candidate_route_discovery(self):
        """Verifies identification of valid candidate paths between origin and destination."""
        gen = CandidateRouteGenerator(self.dkg.graph, self.dkg.road_segments)
        candidates = gen.find_candidate_routes(origin="A0", destination="C2", max_routes=5)

        self.assertGreater(len(candidates), 1, "Expected multiple alternative candidate routes")
        for c in candidates:
            self.assertEqual(c["junctions"][0], "A0")
            self.assertEqual(c["junctions"][-1], "C2")
            self.assertEqual(len(c["edges"]), len(c["junctions"]) - 1)

    def test_05_invalid_input_handling(self):
        """Verifies error handling for missing/invalid origin and destination."""
        gen = CandidateRouteGenerator(self.dkg.graph, self.dkg.road_segments)

        with self.assertRaises(ValueError):
            gen.find_candidate_routes(origin="NON_EXISTENT_NODE", destination="C2")

        with self.assertRaises(ValueError):
            gen.find_candidate_routes(origin="A0", destination="A0")

    def test_06_multi_objective_route_optimization(self):
        """Verifies complete multi-objective optimization, ranking, and selection."""
        optimizer = MultiObjectiveRouteOptimizer(self.dkg)
        res = optimizer.optimize_route(origin="A0", destination="C2", max_routes=5)

        self.assertIn("candidates", res)
        self.assertIn("selected_route", res)
        self.assertGreater(len(res["candidates"]), 1)

        candidates = res["candidates"]
        selected = res["selected_route"]

        # Verify ranking order (composite_cost strictly non-decreasing)
        costs = [c["composite_cost"] for c in candidates]
        self.assertEqual(costs, sorted(costs))

        # Verify selected route properties
        self.assertEqual(selected["rank"], 1)
        self.assertTrue(selected["is_selected"])
        self.assertEqual(selected["route_id"], candidates[0]["route_id"])

        # Check all 4 criteria are present and normalized in [0, 1]
        for c in candidates:
            self.assertGreaterEqual(c["norm_travel_time"], 0.0)
            self.assertLessEqual(c["norm_travel_time"], 1.0)
            self.assertGreaterEqual(c["norm_congestion"], 0.0)
            self.assertLessEqual(c["norm_congestion"], 1.0)
            self.assertGreaterEqual(c["norm_waiting_time"], 0.0)
            self.assertLessEqual(c["norm_waiting_time"], 1.0)
            self.assertGreaterEqual(c["norm_kg_score"], 0.0)
            self.assertLessEqual(c["norm_kg_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
