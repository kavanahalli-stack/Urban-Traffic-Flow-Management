"""
Automated Test Suite for Objective 1
Tests Dynamic Knowledge Graph creation, real-time updates, embeddings, and artifacts.
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from backend.app.knowledge_graph.schema import (
    CongestionLevel,
    TemporalTrend,
    RelationType,
    SemanticTriple,
)
from backend.app.knowledge_graph.dynamic_kg import DynamicKnowledgeGraph
from backend.app.knowledge_graph.embeddings import KnowledgeGraphEmbedder


class TestObjective1(unittest.TestCase):
    """Unit and Integration tests for Objective 1."""

    @classmethod
    def setUpClass(cls):
        cls.net_file = os.path.join(BASE_DIR, "simulation", "network", "urban_network.net.xml")
        cls.dkg = DynamicKnowledgeGraph(cls.net_file)
        cls.embedder = KnowledgeGraphEmbedder(topo_dim=16, embedding_dim=32)

    def test_01_graph_initialization(self):
        """Verifies that SUMO network is parsed and entities/relations are created."""
        self.assertGreater(len(self.dkg.junctions), 0, "No junctions parsed")
        self.assertGreater(len(self.dkg.road_segments), 0, "No road segments parsed")
        self.assertGreater(self.dkg.graph.number_of_edges(), 0, "No relations created in graph")

        # Verify a specific junction structure
        sample_j = list(self.dkg.junctions.values())[0]
        self.assertIsNotNone(sample_j.id)
        self.assertTrue(hasattr(sample_j, "incoming_edges"))
        self.assertTrue(hasattr(sample_j, "outgoing_edges"))

        # Verify a specific road segment structure
        sample_r = list(self.dkg.road_segments.values())[0]
        self.assertGreater(sample_r.length, 0.0)
        self.assertGreater(sample_r.speed_limit, 0.0)
        self.assertEqual(sample_r.congestion_level, CongestionLevel.FREE_FLOW)

    def test_02_dynamic_state_updates(self):
        """Verifies that dynamic traffic metrics update state and temporal trends."""
        sample_eid = list(self.dkg.road_segments.keys())[0]
        r_node = self.dkg.road_segments[sample_eid]

        # Step 1: Normal conditions
        telemetry_step1 = {
            sample_eid: {
                "speed": r_node.speed_limit,
                "vehicle_count": 2,
                "occupancy": 5.0,
                "waiting_time": 0.0,
                "queue_length": 0,
            }
        }
        self.dkg.update_traffic_state(timestamp=10.0, edge_telemetry=telemetry_step1)
        self.assertEqual(self.dkg.road_segments[sample_eid].congestion_level, CongestionLevel.FREE_FLOW)

        # Step 2: Severe congestion spike (speed drops, queue surges)
        telemetry_step2 = {
            sample_eid: {
                "speed": 1.5,  # Very slow
                "vehicle_count": 18,
                "occupancy": 65.0,  # High occupancy
                "waiting_time": 95.0,
                "queue_length": 8,
            }
        }
        self.dkg.update_traffic_state(timestamp=15.0, edge_telemetry=telemetry_step2)

        updated_segment = self.dkg.road_segments[sample_eid]
        self.assertIn(
            updated_segment.congestion_level,
            [CongestionLevel.HEAVY, CongestionLevel.BOTTLENECK],
            "Congestion level did not update to HEAVY or BOTTLENECK under congestion spike"
        )
        self.assertEqual(updated_segment.temporal_trend, TemporalTrend.WORSENING)

        # Step 3: Hotspot detection
        hotspots = self.dkg.get_congestion_hotspots()
        self.assertGreater(len(hotspots), 0, "Congested edge not detected in hotspots")
        self.assertEqual(hotspots[0]["edge_id"], sample_eid)

    def test_03_knowledge_graph_embeddings(self):
        """Verifies that topological and dynamic Knowledge Graph embeddings are computed."""
        self.embedder.fit_topological_embeddings(self.dkg)
        self.assertGreater(len(self.embedder.topo_embeddings), 0)

        # Compute dynamic embeddings
        dyn_embeddings = self.embedder.compute_dynamic_embeddings(self.dkg)
        self.assertEqual(len(dyn_embeddings), len(self.dkg.road_segments))

        sample_eid = list(self.dkg.road_segments.keys())[0]
        emb = dyn_embeddings[sample_eid]
        self.assertEqual(len(emb), 32, f"Expected 32-dim embedding, got {len(emb)}")
        self.assertFalse(any(val is None for val in emb))

    def test_04_triples_export(self):
        """Verifies that semantic RDF-style triples are properly structured."""
        triples = self.dkg.export_triples(timestamp=20.0)
        self.assertGreater(len(triples), 0)
        
        predicates = {t.predicate for t in triples}
        self.assertIn(RelationType.CONNECTS_TO.value, predicates)
        self.assertIn("HAS_CONGESTION_LEVEL", predicates)
        self.assertIn("HAS_TEMPORAL_TREND", predicates)

    def test_05_cytoscape_export(self):
        """Verifies that the graph can be exported in Cytoscape JSON format for frontend."""
        cyto_data = self.dkg.to_cytoscape()
        self.assertIn("nodes", cyto_data)
        self.assertIn("edges", cyto_data)
        self.assertGreater(len(cyto_data["nodes"]), 0)
        self.assertGreater(len(cyto_data["edges"]), 0)


if __name__ == "__main__":
    unittest.main()
