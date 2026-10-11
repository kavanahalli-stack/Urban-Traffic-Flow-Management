"""
Objective 4 Pipeline Orchestrator
Executes Explainable Route Recommendation, factor contribution analysis,
contrastive comparison, Knowledge Graph justification, and exports result artifacts.
"""

import os
import sys
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.explainability.recommendation_engine import ExplainableRecommendationEngine


def run_objective4_pipeline():
    results_dir = os.path.join(BASE_DIR, "results")
    datasets_dir = os.path.join(BASE_DIR, "datasets")
    opt_results_path = os.path.join(results_dir, "route_optimization_results.json")

    if not os.path.exists(opt_results_path):
        raise FileNotFoundError(
            f"Objective 3 output not found at {opt_results_path}. Please run Objective 3 first."
        )

    print("\n=======================================================")
    print(" OBJECTIVE 4: EXPLAINABLE ROUTE RECOMMENDATION")
    print("=======================================================\n")

    # 1. Load Objective 3 Results
    with open(opt_results_path, "r") as f:
        route_data = json.load(f)

    # 2. Instantiate and run Explainable Recommendation Engine
    engine = ExplainableRecommendationEngine(results_dir=results_dir, datasets_dir=datasets_dir)
    result = engine.generate_explanation(route_data)

    sel_id = result["selected_route"]
    factors = result["factor_contributions"]
    alts = result["alternative_comparison"]
    first_alt = alts[0]["alternative_route_id"] if alts else "None"

    print(f"Selected Route: {sel_id}")
    print(f"Travel Time Contribution:    {factors['travel_time']['weighted_contribution']:.4f} ({factors['travel_time']['percentage_contribution']:.1f}%)")
    print(f"Congestion Contribution:     {factors['congestion']['weighted_contribution']:.4f} ({factors['congestion']['percentage_contribution']:.1f}%)")
    print(f"Waiting Time Contribution:   {factors['waiting_time']['weighted_contribution']:.4f} ({factors['waiting_time']['percentage_contribution']:.1f}%)")
    print(f"Knowledge Graph Contribution:{factors['knowledge_graph']['weighted_contribution']:.4f} ({factors['knowledge_graph']['percentage_contribution']:.1f}%)")
    print(f"Alternative Compared:        {first_alt} (Cost Advantage: {abs(alts[0]['cost_difference']):.4f})")
    print("\nExplanation generated successfully.\n")

    print("---------------------------------------------------------------------------------------------------------")
    print("HUMAN-READABLE EXPLANATION:")
    print("---------------------------------------------------------------------------------------------------------")
    print(result["natural_language_explanation"])
    print("---------------------------------------------------------------------------------------------------------\n")

    print("OBJECTIVE 4 PIPELINE COMPLETED SUCCESSFULLY.\n")
    return result


if __name__ == "__main__":
    run_objective4_pipeline()
