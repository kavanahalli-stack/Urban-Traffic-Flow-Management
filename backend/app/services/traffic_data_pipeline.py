"""
Traffic Data Pipeline and Objective 1 Orchestrator
Executes SUMO microscopic simulation, drives the Dynamic Knowledge Graph,
generates embeddings, and outputs datasets and analytical visualizations.
"""

import os
import sys
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script rendering
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.decomposition import PCA

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.knowledge_graph.dynamic_kg import DynamicKnowledgeGraph
from backend.app.knowledge_graph.embeddings import KnowledgeGraphEmbedder
from backend.app.knowledge_graph.schema import CongestionLevel
from backend.app.services.simulation_manager import SumoSimulationManager


class TrafficDataPipeline:
    """
    End-to-End Pipeline implementing Objective 1:
    - Runs SUMO microscopic simulation.
    - Synchronizes live conditions with the Dynamic Knowledge Graph.
    - Computes topological and dynamic Knowledge Graph Embeddings.
    - Exports datasets and visual analytics.
    """

    def __init__(
        self,
        net_file: Optional[str] = None,
        config_file: Optional[str] = None,
        output_dir: Optional[str] = None,
        sample_interval: int = 5,
    ):
        self.net_file = net_file or os.path.join(BASE_DIR, "simulation", "network", "urban_network.net.xml")
        self.config_file = config_file or os.path.join(BASE_DIR, "simulation", "config", "simulation.sumocfg")
        self.datasets_dir = os.path.join(BASE_DIR, "datasets")
        self.graphs_dir = os.path.join(BASE_DIR, "results", "graphs")
        self.sample_interval = sample_interval

        os.makedirs(self.datasets_dir, exist_ok=True)
        os.makedirs(self.graphs_dir, exist_ok=True)

        # Initialize Knowledge Graph and Embedder
        self.dkg = DynamicKnowledgeGraph(self.net_file)
        self.embedder = KnowledgeGraphEmbedder(topo_dim=16, embedding_dim=32)
        self.embedder.fit_topological_embeddings(self.dkg)

        self.sim_manager = SumoSimulationManager(self.config_file)

        # Data collection buffers
        self.all_triples = []
        self.embedding_records = []
        self.telemetry_records = []

    def run_pipeline(self, max_steps: int = 500):
        """
        Executes the simulation loop, updating the Knowledge Graph and embeddings.
        """
        print(f"\n=======================================================")
        print(f" STARTING TRAFFIC SIMULATION & DYNAMIC KG PIPELINE")
        print(f" Max Steps: {max_steps} | Sample Interval: {self.sample_interval}s")
        print(f"=======================================================\n")

        self.sim_manager.start()

        try:
            for step in range(1, max_steps + 1):
                sim_time = self.sim_manager.step()

                if step % self.sample_interval == 0:
                    # 1. Extract telemetry from TraCI
                    telemetry = self.sim_manager.get_edge_telemetry()
                    global_stats = self.sim_manager.get_global_metrics()

                    # 2. Update Dynamic Knowledge Graph
                    self.dkg.update_traffic_state(sim_time, telemetry)

                    # 3. Compute Dynamic Knowledge Graph Embeddings
                    self.embedder.compute_dynamic_embeddings(self.dkg)

                    # 4. Collect Triples
                    triples = self.dkg.export_triples(sim_time)
                    for tr in triples:
                        self.all_triples.append({
                            "timestamp": tr.timestamp,
                            "subject": tr.subject,
                            "predicate": tr.predicate,
                            "object": tr.object,
                            "properties": str(tr.properties),
                        })

                    # 5. Collect Embeddings DataFrame
                    emb_df = self.embedder.export_embeddings_to_df(self.dkg, sim_time)
                    self.embedding_records.append(emb_df)

                    # 6. Collect raw edge telemetry
                    for eid, m in telemetry.items():
                        self.telemetry_records.append({
                            "timestamp": sim_time,
                            "edge_id": eid,
                            "speed": m["speed"],
                            "vehicle_count": m["vehicle_count"],
                            "occupancy": m["occupancy"],
                            "waiting_time": m["waiting_time"],
                            "queue_length": m["queue_length"],
                        })

                    hotspots = self.dkg.get_congestion_hotspots()
                    if step % 50 == 0:
                        print(
                            f"[Step {step:03d} | t={sim_time:05.1f}s] "
                            f"Active Veh: {global_stats.get('active_vehicles', 0):02d} | "
                            f"Hotspots: {len(hotspots):02d} | "
                            f"KG Triples: {len(self.all_triples)}"
                        )

        finally:
            self.sim_manager.stop()

        print("\nSimulation complete. Processing and saving datasets...")
        self._save_datasets()
        print("Generating visual analytics plots...")
        self._generate_visualizations()
        print("\n>>> OBJECTIVE 1 PIPELINE COMPLETED SUCCESSFULLY! <<<\n")

    def _save_datasets(self):
        """Saves all logged simulation and Knowledge Graph datasets to CSV."""
        # 1. Save Telemetry
        if self.telemetry_records:
            df_telem = pd.DataFrame(self.telemetry_records)
            p_telem = os.path.join(self.datasets_dir, "traffic_telemetry.csv")
            df_telem.to_csv(p_telem, index=False)
            print(f" -> Saved {len(df_telem)} telemetry rows to {p_telem}")

        # 2. Save Dynamic KG Snapshots
        if self.dkg.snapshot_records:
            df_snap = pd.DataFrame(self.dkg.snapshot_records)
            p_snap = os.path.join(self.datasets_dir, "dynamic_kg_snapshots.csv")
            df_snap.to_csv(p_snap, index=False)
            print(f" -> Saved {len(df_snap)} KG snapshots to {p_snap}")

        # 3. Save KG Triples
        if self.all_triples:
            df_triples = pd.DataFrame(self.all_triples)
            p_triples = os.path.join(self.datasets_dir, "kg_triples.csv")
            df_triples.to_csv(p_triples, index=False)
            print(f" -> Saved {len(df_triples)} semantic triples to {p_triples}")

        # 4. Save Knowledge Graph Embeddings
        if self.embedding_records:
            df_embs = pd.concat(self.embedding_records, ignore_index=True)
            p_embs = os.path.join(self.datasets_dir, "kg_embeddings.csv")
            df_embs.to_csv(p_embs, index=False)
            print(f" -> Saved {len(df_embs)} embedding records to {p_embs}")

    def _generate_visualizations(self):
        """Generates analytical visualization plots for Objective 1."""
        df_snap = pd.DataFrame(self.dkg.snapshot_records)

        # -------------------------------------------------------------
        # Plot 1: Dynamic Knowledge Graph Topology & Congestion Overlay
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(12, 10))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#1E293B")

        # Position junctions by coordinate
        pos = {}
        for jid, jnode in self.dkg.junctions.items():
            pos[jid] = (jnode.x, jnode.y)

        # Determine edge positions (midpoint between junctions)
        for eid, rnode in self.dkg.road_segments.items():
            if rnode.from_junction in pos and rnode.to_junction in pos:
                p1 = np.array(pos[rnode.from_junction])
                p2 = np.array(pos[rnode.to_junction])
                pos[eid] = tuple((p1 + p2) / 2.0)

        # Node colors based on peak congestion state
        color_map = {
            "FREE_FLOW": "#22C55E",   # Green
            "MODERATE": "#EAB308",    # Yellow
            "HEAVY": "#F97316",       # Orange
            "BOTTLENECK": "#EF4444",  # Red
        }

        # Draw structural graph edges
        edge_colors = []
        for u, v in self.dkg.graph.edges():
            edge_colors.append("#475569")

        nx.draw_networkx_edges(
            self.dkg.graph, pos,
            ax=ax,
            edge_color="#334155",
            alpha=0.6,
            arrows=True,
            arrowsize=10,
            width=1.2,
        )

        # Draw Junction nodes
        j_nodes = list(self.dkg.junctions.keys())
        nx.draw_networkx_nodes(
            self.dkg.graph, pos,
            nodelist=j_nodes,
            node_color="#38BDF8",
            node_size=350,
            ax=ax,
            label="Junction (Intersection)"
        )

        # Draw RoadSegment nodes color-coded by congestion level
        for c_state, col in color_map.items():
            c_edges = [
                eid for eid, r in self.dkg.road_segments.items()
                if r.congestion_level.value == c_state
            ]
            if c_edges:
                nx.draw_networkx_nodes(
                    self.dkg.graph, pos,
                    nodelist=c_edges,
                    node_color=col,
                    node_size=200,
                    ax=ax,
                    label=f"Road Segment ({c_state})"
                )

        # Draw Junction labels
        j_labels = {j: j for j in j_nodes if not any(b in j for b in ["bottom", "top", "left", "right"])}
        nx.draw_networkx_labels(self.dkg.graph, pos, labels=j_labels, font_size=9, font_color="#F8FAFC", ax=ax)

        ax.set_title(
            "Objective 1: Dynamic Knowledge Graph - Real-Time Traffic State Representation",
            fontsize=14,
            fontweight="bold",
            color="#F8FAFC",
            pad=15,
        )
        legend = ax.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC", loc="upper left")
        ax.axis("off")
        plt.tight_layout()

        plot1_path = os.path.join(self.graphs_dir, "dynamic_knowledge_graph.png")
        plt.savefig(plot1_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f" -> Saved DKG plot to {plot1_path}")

        # -------------------------------------------------------------
        # Plot 2: Temporal Traffic Condition Curves
        # -------------------------------------------------------------
        if not df_snap.empty:
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
            fig.patch.set_facecolor("#0F172A")
            for ax in (ax1, ax2, ax3):
                ax.set_facecolor("#1E293B")
                ax.grid(True, color="#334155", linestyle="--", alpha=0.5)
                ax.tick_params(colors="#94A3B8")

            # Identify the top 3 most congested corridors
            top_edges = (
                df_snap.groupby("edge_id")["waiting_time"]
                .max()
                .sort_values(ascending=False)
                .head(3)
                .index.tolist()
            )

            palette = ["#38BDF8", "#F43F5E", "#A855F7"]
            for idx, eid in enumerate(top_edges):
                sub = df_snap[df_snap["edge_id"] == eid].sort_values("timestamp")
                color = palette[idx % len(palette)]
                ax1.plot(sub["timestamp"], sub["speed"], label=f"Corridor {eid}", color=color, linewidth=2)
                ax2.plot(sub["timestamp"], sub["queue_length"], label=f"Corridor {eid}", color=color, linewidth=2)
                ax3.plot(sub["timestamp"], sub["waiting_time"], label=f"Corridor {eid}", color=color, linewidth=2)

            ax1.set_ylabel("Mean Speed (m/s)", color="#F8FAFC", fontsize=11)
            ax1.set_title("Temporal Traffic Dynamics Across Arterial Corridors", color="#F8FAFC", fontsize=13, fontweight="bold")
            ax1.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC")

            ax2.set_ylabel("Queue Length (Veh)", color="#F8FAFC", fontsize=11)
            ax2.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC")

            ax3.set_ylabel("Waiting Time (s)", color="#F8FAFC", fontsize=11)
            ax3.set_xlabel("Simulation Time (Seconds)", color="#F8FAFC", fontsize=11)
            ax3.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC")

            plt.tight_layout()
            plot2_path = os.path.join(self.graphs_dir, "temporal_congestion_trends.png")
            plt.savefig(plot2_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close()
            print(f" -> Saved temporal trends plot to {plot2_path}")

        # -------------------------------------------------------------
        # Plot 3: Knowledge Graph Embedding Projection (PCA 2D)
        # -------------------------------------------------------------
        p_embs = os.path.join(self.datasets_dir, "kg_embeddings.csv")
        if os.path.exists(p_embs):
            df_embs = pd.read_csv(p_embs)
            emb_cols = [c for c in df_embs.columns if c.startswith("emb_")]

            if len(emb_cols) >= 2 and len(df_embs) > 10:
                pca = PCA(n_components=2, random_state=42)
                pca_result = pca.fit_transform(df_embs[emb_cols].values)
                df_embs["pca_1"] = pca_result[:, 0]
                df_embs["pca_2"] = pca_result[:, 1]

                fig, ax = plt.subplots(figsize=(10, 7))
                fig.patch.set_facecolor("#0F172A")
                ax.set_facecolor("#1E293B")
                ax.grid(True, color="#334155", linestyle="--", alpha=0.5)
                ax.tick_params(colors="#94A3B8")

                c_colors = {
                    "FREE_FLOW": "#22C55E",
                    "MODERATE": "#EAB308",
                    "HEAVY": "#F97316",
                    "BOTTLENECK": "#EF4444",
                }

                for c_label, col in c_colors.items():
                    sub = df_embs[df_embs["congestion_level"] == c_label]
                    if not sub.empty:
                        ax.scatter(
                            sub["pca_1"], sub["pca_2"],
                            c=col,
                            label=f"{c_label} (n={len(sub)})",
                            alpha=0.75,
                            edgecolors="none",
                            s=40
                        )

                ax.set_title(
                    "Objective 1: Knowledge Graph Embedding Space (PCA 2D Projection)\n"
                    f"Variance Explained: PC1={pca.explained_variance_ratio_[0]*100:.1f}%, PC2={pca.explained_variance_ratio_[1]*100:.1f}%",
                    fontsize=12,
                    fontweight="bold",
                    color="#F8FAFC",
                    pad=12,
                )
                ax.set_xlabel("Principal Component 1 (Topological & Dynamic Latent Dim)", color="#F8FAFC", fontsize=10)
                ax.set_ylabel("Principal Component 2 (Traffic State Dimension)", color="#F8FAFC", fontsize=10)
                ax.legend(facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC", loc="best")

                plt.tight_layout()
                plot3_path = os.path.join(self.graphs_dir, "kg_embedding_tsne.png")
                plt.savefig(plot3_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
                plt.close()
                print(f" -> Saved KG embedding projection plot to {plot3_path}")


if __name__ == "__main__":
    pipeline = TrafficDataPipeline()
    pipeline.run_pipeline(max_steps=500)
