"""
Knowledge-Graph-Based Justification Engine (Objective 4)
Extracts semantic traffic facts from the Dynamic Knowledge Graph (Objective 1)
to substantiate route selection decisions with real network entities and states.
"""

import os
from typing import Dict, Any, List, Optional
import pandas as pd


class KGReasoner:
    """
    Extracts Knowledge Graph semantic justifications for the selected route
    by comparing its constituent edges and junctions against alternatives.
    """

    def __init__(self, snapshot_csv: Optional[str] = None):
        self.snapshot_csv = snapshot_csv
        self.snapshots_df: Optional[pd.DataFrame] = None
        if snapshot_csv and os.path.exists(snapshot_csv):
            self.snapshots_df = pd.read_csv(snapshot_csv)

    def extract_justification(
        self,
        selected_route: Dict[str, Any],
        key_alternative: Optional[Dict[str, Any]] = None,
        timestamp: float = 350.0,
    ) -> Dict[str, Any]:
        """
        Inspects semantic DKG states for the segments along the selected route
        and compares them against the rejected alternative route.
        """
        sel_edges = selected_route.get("edges", [])
        sel_junctions = selected_route.get("junctions", [])

        alt_edges = key_alternative.get("edges", []) if key_alternative else []
        alt_id = key_alternative.get("route_id", "Alternative") if key_alternative else "Alternative"

        sel_edge_states = []
        alt_edge_states = []

        if self.snapshots_df is not None and not self.snapshots_df.empty:
            # Filter closest timestamp
            avail_t = self.snapshots_df["timestamp"].unique()
            closest_t = avail_t[abs(avail_t - timestamp).argmin()]
            sub_df = self.snapshots_df[self.snapshots_df["timestamp"] == closest_t]

            for eid in sel_edges:
                row = sub_df[sub_df["edge_id"] == eid]
                if not row.empty:
                    sel_edge_states.append({
                        "edge_id": eid,
                        "congestion_level": row.iloc[0]["congestion_level"],
                        "temporal_trend": row.iloc[0]["temporal_trend"],
                        "queue_length": int(row.iloc[0]["queue_length"]),
                        "waiting_time": float(row.iloc[0]["waiting_time"]),
                    })

            for eid in alt_edges:
                row = sub_df[sub_df["edge_id"] == eid]
                if not row.empty:
                    alt_edge_states.append({
                        "edge_id": eid,
                        "congestion_level": row.iloc[0]["congestion_level"],
                        "temporal_trend": row.iloc[0]["temporal_trend"],
                        "queue_length": int(row.iloc[0]["queue_length"]),
                        "waiting_time": float(row.iloc[0]["waiting_time"]),
                    })

        # Identify bottleneck or high-queue segments on alternative vs selected
        alt_bottlenecks = [e["edge_id"] for e in alt_edge_states if e["congestion_level"] in ["HEAVY", "BOTTLENECK"]]
        alt_worsening = [e["edge_id"] for e in alt_edge_states if e["temporal_trend"] == "WORSENING"]
        sel_bottlenecks = [e["edge_id"] for e in sel_edge_states if e["congestion_level"] in ["HEAVY", "BOTTLENECK"]]

        # Formulate grounded natural text
        reasons = []
        reasons.append(
            f"The Dynamic Knowledge Graph confirms that {selected_route['route_id']} maintains an overall situational risk score of {selected_route['raw_kg_score']}."
        )

        if alt_bottlenecks:
            bottleneck_str = ", ".join(alt_bottlenecks)
            reasons.append(
                f"In contrast, alternative route {alt_id} traverses segments ({bottleneck_str}) classified as active congestion hotspots in the graph."
            )

        if alt_worsening:
            worsening_str = ", ".join(alt_worsening)
            reasons.append(
                f"The Knowledge Graph also detects a WORSENING temporal congestion trend on {worsening_str}, signaling impending queue spillover along the alternative path."
            )

        if not sel_bottlenecks:
            reasons.append(
                f"By steering clear of central intersection bottlenecks, {selected_route['route_id']} avoids heavy queuing and achieves minimal relational graph penalties."
            )

        justification_text = " ".join(reasons)

        return {
            "justification_text": justification_text,
            "selected_edge_states": sel_edge_states,
            "alternative_edge_states": alt_edge_states,
            "avoided_bottlenecks": alt_bottlenecks,
            "avoided_worsening_segments": alt_worsening,
        }
