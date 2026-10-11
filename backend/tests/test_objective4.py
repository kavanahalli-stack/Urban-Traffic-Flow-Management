"""
Automated Test Suite for Objective 4: Explainable Route Recommendation
Tests factor contribution analysis, contrastive route comparison, Knowledge Graph
justification synthesis, JSON/CSV exports, and output integrity.
"""

import os
import sys
import json
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.explainability.factor_analyzer import FactorAnalyzer
from backend.app.explainability.contrastive_comparator import ContrastiveComparator
from backend.app.explainability.kg_reasoner import KGReasoner
from backend.app.explainability.recommendation_engine import ExplainableRecommendationEngine


class TestObjective4(unittest.TestCase):
    """Unit and Integration tests for Objective 4."""

    @classmethod
    def setUpClass(cls):
        cls.opt_result_path = os.path.join(BASE_DIR, "results", "route_optimization_results.json")
        cls.assertTrue(os.path.exists(cls.opt_result_path), "Missing Objective 3 route_optimization_results.json")

        with open(cls.opt_result_path, "r") as f:
            cls.route_data = json.load(f)

        cls.weights = cls.route_data["weights_used"]
        cls.selected_route = cls.route_data["selected_route"]
        cls.candidates = cls.route_data["candidates"]
        cls.engine = ExplainableRecommendationEngine(
            results_dir=os.path.join(BASE_DIR, "results"),
            datasets_dir=os.path.join(BASE_DIR, "datasets"),
        )

    def test_01_selected_route_identification(self):
        """Verifies that the selected route from Objective 3 is accurately loaded."""
        self.assertIsNotNone(self.selected_route)
        self.assertEqual(self.selected_route["route_id"], "Route_1")
        self.assertEqual(self.selected_route["rank"], 1)
        self.assertTrue(self.selected_route["is_selected"])
        self.assertIn("edges", self.selected_route)
        self.assertIn("junctions", self.selected_route)

    def test_02_factor_contribution_calculation(self):
        """Verifies mathematical factor contribution decomposition and consistency with composite cost."""
        analyzer = FactorAnalyzer(self.weights)
        contributions = analyzer.analyze_contributions(self.selected_route)

        self.assertIn("travel_time", contributions)
        self.assertIn("congestion", contributions)
        self.assertIn("waiting_time", contributions)
        self.assertIn("knowledge_graph", contributions)

        # Check: C_i = w_i * norm_value
        c_time = contributions["travel_time"]
        self.assertAlmostEqual(
            c_time.weighted_contribution,
            self.weights["w_travel_time"] * self.selected_route["norm_travel_time"],
            places=4,
        )

        c_cong = contributions["congestion"]
        self.assertAlmostEqual(
            c_cong.weighted_contribution,
            self.weights["w_congestion"] * self.selected_route["norm_congestion"],
            places=4,
        )

        # Total sum of weighted contributions must match composite cost
        total_contrib = (
            c_time.weighted_contribution
            + c_cong.weighted_contribution
            + contributions["waiting_time"].weighted_contribution
            + contributions["knowledge_graph"].weighted_contribution
        )
        self.assertAlmostEqual(total_contrib, self.selected_route["composite_cost"], places=3)

    def test_03_contrastive_comparison_actual_data(self):
        """Verifies that pairwise contrastive comparisons use real Objective 3 data."""
        comparator = ContrastiveComparator()
        comparisons = comparator.compare_routes(self.selected_route, self.candidates)

        # 6 candidates total, so 5 alternatives
        self.assertEqual(len(comparisons), len(self.candidates) - 1)

        # Check comparison against Route_2 (which has shorter nominal travel time)
        r2_comp = next((c for c in comparisons if c.alternative_route_id == "Route_2"), None)
        self.assertIsNotNone(r2_comp)
        # Selected Route_1 has travel time 188.38 vs Route_2's 173.06 -> delta is positive
        self.assertGreater(r2_comp.delta_travel_time, 0.0)
        # But Route_1 has lower waiting time (753 vs 851) -> delta is negative
        self.assertLess(r2_comp.delta_waiting_time, 0.0)
        # Composite cost difference must be negative (Route_1 is cheaper)
        self.assertLess(r2_comp.cost_difference, 0.0)
        self.assertIn("Route_2", r2_comp.comparative_summary)

    def test_04_knowledge_graph_justification(self):
        """Verifies that Knowledge Graph facts are extracted and reflected in the justification."""
        snapshot_csv = os.path.join(BASE_DIR, "datasets", "dynamic_kg_snapshots.csv")
        reasoner = KGReasoner(snapshot_csv)

        key_alt = next((c for c in self.candidates if c["route_id"] == "Route_2"), None)
        kg_data = reasoner.extract_justification(self.selected_route, key_alt)

        self.assertIn("justification_text", kg_data)
        self.assertGreater(len(kg_data["justification_text"]), 20)
        self.assertIn("Route_1", kg_data["justification_text"])

    def test_05_end_to_end_explanation_and_artifacts(self):
        """Verifies full explanation generation and export file creation."""
        result = self.engine.generate_explanation(self.route_data)

        # Check JSON schema compliance
        self.assertEqual(result["origin"], "A0")
        self.assertEqual(result["destination"], "C2")
        self.assertEqual(result["selected_route"], "Route_1")
        self.assertIn("factor_contributions", result)
        self.assertIn("alternative_comparison", result)
        self.assertIn("knowledge_graph_justification", result)
        self.assertIn("natural_language_explanation", result)

        # Check required files on disk
        results_dir = os.path.join(BASE_DIR, "results")
        json_file = os.path.join(results_dir, "explainable_route_recommendation.json")
        csv_file = os.path.join(results_dir, "explainable_route_recommendation.csv")
        plot1 = os.path.join(results_dir, "graphs", "explainable_route_contribution.png")
        plot2 = os.path.join(results_dir, "graphs", "route_contrastive_comparison.png")

        self.assertTrue(os.path.exists(json_file))
        self.assertTrue(os.path.exists(csv_file))
        self.assertTrue(os.path.exists(plot1))
        self.assertTrue(os.path.exists(plot2))


if __name__ == "__main__":
    unittest.main()
