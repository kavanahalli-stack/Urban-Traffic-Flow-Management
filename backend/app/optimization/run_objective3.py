"""
Objective 3 Pipeline Orchestrator
Executes Multi-Objective Route Optimization using:
1. Dynamic Knowledge Graph real-time states (Objective 1)
2. Uncertainty-Aware travel-time predictions (Objective 2)
3. Congestion, waiting time, and KG information scores
Exports comparison CSV/JSON and multi-criteria comparison charts.
"""

import os
import sys
import json
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.knowledge_graph.dynamic_kg import DynamicKnowledgeGraph
from backend.app.optimization.cost_functions import RoutingWeights
from backend.app.optimization.route_optimizer import MultiObjectiveRouteOptimizer


def run_objective3_pipeline(
    origin: str = "A0",
    destination: str = "C2",
    peak_timestamp: float = 350.0,
) -> Dict[str, Any]:
    net_file = os.path.join(BASE_DIR, "simulation", "network", "urban_network.net.xml")
    snapshot_csv = os.path.join(BASE_DIR, "datasets", "dynamic_kg_snapshots.csv")
    predictions_csv = os.path.join(BASE_DIR, "results", "predictions", "travel_time_predictions.csv")
    results_dir = os.path.join(BASE_DIR, "results")
    graphs_dir = os.path.join(results_dir, "graphs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)

    print("\n=======================================================")
    print(" STARTING OBJECTIVE 3: MULTI-OBJECTIVE ROUTE OPTIMIZATION")
    print(f" OD Pair: {origin} -> {destination} | Peak Timestamp: {peak_timestamp}s")
    print("=======================================================\n")

    # 1. Initialize Dynamic Knowledge Graph
    dkg = DynamicKnowledgeGraph(net_file)

    # 2. Replay Dynamic Traffic State at Peak Timestamp
    if os.path.exists(snapshot_csv):
        df_snap = pd.read_csv(snapshot_csv)
        # Find closest available timestamp
        available_timestamps = df_snap["timestamp"].unique()
        closest_t = available_timestamps[np.argmin(np.abs(available_timestamps - peak_timestamp))]
        sub_snap = df_snap[df_snap["timestamp"] == closest_t]

        telemetry_map = {}
        for _, row in sub_snap.iterrows():
            telemetry_map[row["edge_id"]] = {
                "speed": float(row["speed"]),
                "vehicle_count": int(row.get("vehicle_count", 0)),
                "occupancy": float(row["occupancy"]),
                "waiting_time": float(row["waiting_time"]),
                "queue_length": int(row["queue_length"]),
            }
        dkg.update_traffic_state(timestamp=closest_t, edge_telemetry=telemetry_map)
        print(f"[Objective 3] Ingested live DKG traffic state for t={closest_t}s ({len(telemetry_map)} edges).")

    # 3. Load Travel Time Predictions from Objective 2
    pred_time_map = {}
    if os.path.exists(predictions_csv):
        df_pred = pd.read_csv(predictions_csv)
        # Average predicted travel time per edge over evaluation window
        edge_avg_preds = df_pred.groupby("edge_id")["pred_mean"].mean()
        pred_time_map = edge_avg_preds.to_dict()
        print(f"[Objective 3] Ingested {len(pred_time_map)} Objective 2 LSTM travel-time predictions.")

    # 4. Initialize Multi-Objective Route Optimizer
    # Configurable weights balancing all 4 criteria
    custom_weights = RoutingWeights(
        w_travel_time=0.35,
        w_congestion=0.25,
        w_waiting_time=0.20,
        w_kg_penalty=0.20,
    )

    optimizer = MultiObjectiveRouteOptimizer(
        dkg=dkg,
        default_weights=custom_weights,
        predicted_travel_times=pred_time_map,
    )

    # 5. Run Optimization
    opt_result = optimizer.optimize_route(
        origin=origin,
        destination=destination,
        weights=custom_weights,
        max_routes=6,
    )

    candidates = opt_result["candidates"]
    selected = opt_result["selected_route"]

    print("\nCandidate Routes Evaluated:")
    print("---------------------------------------------------------------------------------------------------------")
    print(f"{'Route ID':<10} | {'Edges':<24} | {'Time(s)':<8} | {'Congest':<8} | {'Wait(s)':<8} | {'KG Score':<8} | {'Cost':<6} | {'Rank'}")
    print("---------------------------------------------------------------------------------------------------------")

    table_records = []
    for c in candidates:
        edge_str = "->".join(c["edges"])
        is_sel_str = " (SELECTED)" if c["is_selected"] else ""
        print(
            f"{c['route_id']:<10} | {edge_str:<24} | {c['raw_travel_time']:<8.1f} | "
            f"{c['raw_congestion']:<8.3f} | {c['raw_waiting_time']:<8.1f} | {c['raw_kg_score']:<8.1f} | "
            f"{c['composite_cost']:<6.3f} | #{c['rank']}{is_sel_str}"
        )
        table_records.append({
            "route_id": c["route_id"],
            "path": " -> ".join(c["junctions"]),
            "edges": " -> ".join(c["edges"]),
            "travel_time_sec": c["raw_travel_time"],
            "congestion_index": c["raw_congestion"],
            "waiting_time_sec": c["raw_waiting_time"],
            "kg_score": c["raw_kg_score"],
            "norm_travel_time": c["norm_travel_time"],
            "norm_congestion": c["norm_congestion"],
            "norm_waiting_time": c["norm_waiting_time"],
            "norm_kg_score": c["norm_kg_score"],
            "composite_cost": c["composite_cost"],
            "rank": c["rank"],
            "is_selected": c["is_selected"],
        })
    print("---------------------------------------------------------------------------------------------------------")
    print(f"\nOptimal Route Selected: {selected['route_id']} with Composite Cost = {selected['composite_cost']}\n")

    # 6. Save JSON & CSV Outputs
    json_path = os.path.join(results_dir, "route_optimization_results.json")
    with open(json_path, "w") as f:
        json.dump(opt_result, f, indent=2)
    print(f" -> Saved optimization results JSON to {json_path}")

    csv_path = os.path.join(results_dir, "route_optimization_comparison.csv")
    df_comp = pd.DataFrame(table_records)
    df_comp.to_csv(csv_path, index=False)
    print(f" -> Saved candidate comparison CSV to {csv_path}")

    # 7. Generate Multi-Objective Route Comparison Visualization
    _generate_comparison_visualization(df_comp, custom_weights, graphs_dir)

    print("\n>>> OBJECTIVE 3 PIPELINE COMPLETED SUCCESSFULLY! <<<\n")
    return opt_result


def _generate_comparison_visualization(
    df: pd.DataFrame,
    weights: RoutingWeights,
    graphs_dir: str,
):
    """
    Generates a publication-quality diagnostic visualization comparing candidate routes
    across composite scores and the four normalized criteria.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0F172A")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1E293B")
        ax.grid(True, color="#334155", linestyle="--", alpha=0.5)
        ax.tick_params(colors="#94A3B8")

    # Plot 1: Composite Multi-Objective Cost Ranking
    routes = df["route_id"].tolist()
    costs = df["composite_cost"].tolist()
    colors = ["#22C55E" if s else "#38BDF8" for s in df["is_selected"]]

    bars = ax1.bar(routes, costs, color=colors, width=0.55, edgecolor="#0F172A", linewidth=1.5)
    ax1.set_ylabel("Composite Optimization Cost (Lower is Better)", color="#F8FAFC", fontsize=11)
    ax1.set_title(
        f"Candidate Route Ranking\n(Weights: T={weights.w_travel_time}, C={weights.w_congestion}, W={weights.w_waiting_time}, KG={weights.w_kg_penalty})",
        color="#F8FAFC",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    for bar, c in zip(bars, costs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{c:.3f}",
            ha="center",
            color="#F8FAFC",
            fontsize=10,
            fontweight="bold",
        )

    # Plot 2: Grouped Normalized Criteria Breakdown
    x = np.arange(len(routes))
    width = 0.2

    ax2.bar(x - 1.5 * width, df["norm_travel_time"], width, label="Travel Time", color="#38BDF8")
    ax2.bar(x - 0.5 * width, df["norm_congestion"], width, label="Congestion", color="#EAB308")
    ax2.bar(x + 0.5 * width, df["norm_waiting_time"], width, label="Waiting Time", color="#F97316")
    ax2.bar(x + 1.5 * width, df["norm_kg_score"], width, label="KG Score", color="#EF4444")

    ax2.set_xticks(x)
    ax2.set_xticklabels(routes, color="#F8FAFC")
    ax2.set_ylabel("Normalized Criterion Cost [0.0 - 1.0]", color="#F8FAFC", fontsize=11)
    ax2.set_title("Multi-Objective Criteria Breakdown by Candidate Route", color="#F8FAFC", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC", loc="upper left")

    plt.suptitle("Objective 3: Multi-Objective Route Optimization & Comparative Evaluation", color="#F8FAFC", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    out_plot = os.path.join(graphs_dir, "route_multi_objective_comparison.png")
    plt.savefig(out_plot, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f" -> Saved route comparison plot to {out_plot}")


if __name__ == "__main__":
    run_objective3_pipeline()
