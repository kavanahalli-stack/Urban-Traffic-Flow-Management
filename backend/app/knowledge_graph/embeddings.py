"""
Knowledge Graph Embedding Module
Generates dense vector embeddings representing both the structural network topology
and real-time dynamic traffic states (Objective 1).
"""

import os
import random
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import networkx as nx

from .dynamic_kg import DynamicKnowledgeGraph
from .schema import CongestionLevel, TemporalTrend


class DynamicKGEmbeddingModel(nn.Module):
    """
    Neural projection model that fuses static topological graph embeddings
    with dynamic real-time traffic condition features into a joint latent space.
    """

    def __init__(self, topo_dim: int = 16, dynamic_feature_dim: int = 11, embedding_dim: int = 32):
        super(DynamicKGEmbeddingModel, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(topo_dim + dynamic_feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, topo_vec: torch.Tensor, dynamic_vec: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([topo_vec, dynamic_vec], dim=-1)
        return self.encoder(combined)


class KnowledgeGraphEmbedder:
    """
    Learns and maintains Knowledge Graph Embeddings for all traffic entities.
    1. Structural Embeddings: Captures road network topology via biased random walks (Node2Vec style).
    2. Dynamic Feature Encoding: Encodes real-time speed, density, queue, and congestion category.
    3. Joint Embedding Fusion: Generates time-dependent embedding vectors for each road entity.
    """

    def __init__(self, topo_dim: int = 16, embedding_dim: int = 32, seed: int = 42):
        self.topo_dim = topo_dim
        self.embedding_dim = embedding_dim
        self.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.topo_embeddings: Dict[str, np.ndarray] = {}
        self.dynamic_embeddings: Dict[str, np.ndarray] = {}
        self.fusion_model = DynamicKGEmbeddingModel(
            topo_dim=topo_dim,
            dynamic_feature_dim=11,  # 4 continuous + 4 congestion one-hot + 3 trend one-hot
            embedding_dim=embedding_dim,
        )
        self.fusion_model.eval()

    def generate_random_walks(
        self, graph: nx.Graph, num_walks: int = 10, walk_length: int = 15
    ) -> List[List[str]]:
        """Generates random walk paths over the Knowledge Graph network."""
        walks = []
        nodes = list(graph.nodes())
        for _ in range(num_walks):
            random.shuffle(nodes)
            for node in nodes:
                walk = [node]
                curr = node
                for _ in range(walk_length - 1):
                    neighbors = list(graph.neighbors(curr))
                    if not neighbors:
                        break
                    curr = random.choice(neighbors)
                    walk.append(curr)
                walks.append(walk)
        return walks

    def fit_topological_embeddings(self, dkg: DynamicKnowledgeGraph):
        """
        Learns structural embeddings for all junctions and road segments
        based on graph random walks and spectral co-occurrence matrix factorization.
        """
        # Convert multi-directed graph to undirected graph for structural proximity
        undirected_g = dkg.graph.to_undirected()
        nodes = list(undirected_g.nodes())
        node2idx = {n: i for i, n in enumerate(nodes)}
        n_count = len(nodes)

        print(f"[KGEmbedder] Fitting topological graph embeddings for {n_count} entities...")

        # Construct random-walk transition matrix
        adj = nx.to_numpy_array(undirected_g, nodelist=nodes)
        degree = np.sum(adj, axis=1, keepdims=True)
        degree[degree == 0] = 1.0
        transition_matrix = adj / degree

        # Compute multi-step graph diffusion (k-step structural proximity)
        k_step_sim = np.eye(n_count)
        p_step = transition_matrix.copy()
        for _ in range(3):
            k_step_sim += p_step
            p_step = np.dot(p_step, transition_matrix)

        # Truncated SVD / Eigendecomposition for topological embeddings
        u, s, vt = np.linalg.svd(k_step_sim)
        embed_matrix = u[:, : self.topo_dim] * np.sqrt(s[: self.topo_dim])

        # Normalize embeddings
        norms = np.linalg.norm(embed_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embed_matrix = embed_matrix / norms

        for node, idx in node2idx.items():
            self.topo_embeddings[node] = embed_matrix[idx].astype(np.float32)

        print(f"[KGEmbedder] Successfully generated {self.topo_dim}-dim topological embeddings.")

    def _encode_dynamic_features(self, r_node) -> np.ndarray:
        """
        Encodes real-time traffic state metrics into an 11-dimensional numerical vector:
        - 4 continuous metrics: speed_ratio, density, occupancy, waiting_time
        - 4 one-hot elements for CongestionLevel
        - 3 one-hot elements for TemporalTrend
        """
        # 1. Continuous features (scaled)
        f_speed = float(r_node.speed_ratio)
        f_density = min(1.0, float(r_node.density) / 100.0)
        f_occupancy = min(1.0, float(r_node.occupancy) / 100.0)
        f_wait = min(1.0, float(r_node.waiting_time) / 120.0)

        # 2. CongestionLevel one-hot
        c_map = {
            CongestionLevel.FREE_FLOW: [1.0, 0.0, 0.0, 0.0],
            CongestionLevel.MODERATE: [0.0, 1.0, 0.0, 0.0],
            CongestionLevel.HEAVY: [0.0, 0.0, 1.0, 0.0],
            CongestionLevel.BOTTLENECK: [0.0, 0.0, 0.0, 1.0],
        }
        f_congestion = c_map.get(r_node.congestion_level, [1.0, 0.0, 0.0, 0.0])

        # 3. TemporalTrend one-hot
        t_map = {
            TemporalTrend.IMPROVING: [1.0, 0.0, 0.0],
            TemporalTrend.STABLE: [0.0, 1.0, 0.0],
            TemporalTrend.WORSENING: [0.0, 0.0, 1.0],
        }
        f_trend = t_map.get(r_node.temporal_trend, [0.0, 1.0, 0.0])

        features = [f_speed, f_density, f_occupancy, f_wait] + f_congestion + f_trend
        return np.array(features, dtype=np.float32)

    def compute_dynamic_embeddings(self, dkg: DynamicKnowledgeGraph) -> Dict[str, np.ndarray]:
        """
        Computes joint structural + dynamic state Knowledge Graph embeddings
        for all road segment entities at the current simulation timestamp.
        """
        if not self.topo_embeddings:
            self.fit_topological_embeddings(dkg)

        current_embeddings = {}
        with torch.no_grad():
            for eid, r_node in dkg.road_segments.items():
                topo_vec = self.topo_embeddings.get(eid, np.zeros(self.topo_dim, dtype=np.float32))
                dyn_vec = self._encode_dynamic_features(r_node)

                t_topo = torch.tensor(topo_vec).unsqueeze(0)
                t_dyn = torch.tensor(dyn_vec).unsqueeze(0)

                joint_embed = self.fusion_model(t_topo, t_dyn).squeeze(0).numpy()
                current_embeddings[eid] = joint_embed
                self.dynamic_embeddings[eid] = joint_embed

        return current_embeddings

    def get_embedding(self, entity_id: str) -> Optional[np.ndarray]:
        """Retrieves the latest embedding vector for a given entity."""
        return self.dynamic_embeddings.get(entity_id, self.topo_embeddings.get(entity_id))

    def export_embeddings_to_df(
        self, dkg: DynamicKnowledgeGraph, timestamp: float
    ) -> pd.DataFrame:
        """Exports the latest dynamic embeddings into a structured Pandas DataFrame."""
        rows = []
        for eid, r_node in dkg.road_segments.items():
            emb = self.get_embedding(eid)
            if emb is not None:
                record = {
                    "timestamp": timestamp,
                    "edge_id": eid,
                    "congestion_level": r_node.congestion_level.value,
                    "temporal_trend": r_node.temporal_trend.value,
                    "speed": r_node.current_speed,
                }
                for i, val in enumerate(emb):
                    record[f"emb_{i}"] = round(float(val), 5)
                rows.append(record)
        return pd.DataFrame(rows)
