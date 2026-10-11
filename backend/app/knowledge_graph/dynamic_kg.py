"""
Dynamic Knowledge Graph Core Implementation
Builds and maintains the topological and real-time temporal Knowledge Graph
representing urban traffic conditions (Objective 1).
"""

import os
import sys
from typing import Dict, List, Any, Optional, Tuple
from collections import deque
import networkx as nx

from .schema import (
    CongestionLevel,
    TemporalTrend,
    RelationType,
    JunctionNode,
    RoadSegmentNode,
    SemanticTriple,
)

# Ensure SUMO tools are accessible
if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib


class DynamicKnowledgeGraph:
    """
    Dynamic Knowledge Graph for real-time urban traffic representation.
    Maintains:
    1. Static topology: Intersections (Junctions), Road Segments, and their relational links.
    2. Dynamic traffic attributes: Speed, density, occupancy, waiting time, congestion level, trend.
    3. Historical snapshots for temporal trend reasoning and time-series extraction.
    """

    def __init__(self, net_file: Optional[str] = None):
        # Internal heterogeneous directed graph
        self.graph = nx.MultiDiGraph()
        
        # Entity registries
        self.junctions: Dict[str, JunctionNode] = {}
        self.road_segments: Dict[str, RoadSegmentNode] = {}
        
        # History buffer for rolling trend computation (stores last 5 observations per edge)
        self.edge_history: Dict[str, deque] = {}
        
        # Snapshots logged over simulation time
        self.snapshot_records: List[Dict[str, Any]] = []
        self.current_timestamp: float = 0.0

        if net_file and os.path.exists(net_file):
            self.load_from_sumo_net(net_file)

    def load_from_sumo_net(self, net_file: str):
        """
        Parses SUMO network XML and populates the Knowledge Graph with
        Junction and RoadSegment entities and their structural relationships.
        """
        net = sumolib.net.readNet(net_file)
        print(f"[DynamicKG] Parsing SUMO network from {net_file}...")

        # 1. Add Junction entities
        for node in net.getNodes():
            nid = node.getID()
            coord = node.getCoord()
            is_tls = node.getType() == "traffic_light"
            
            j_node = JunctionNode(
                id=nid,
                type=node.getType(),
                x=coord[0],
                y=coord[1],
                is_tls=is_tls,
            )
            self.junctions[nid] = j_node
            self.graph.add_node(nid, entity_type="Junction", **j_node.model_dump())

        # 2. Add RoadSegment entities
        valid_edges = [e for e in net.getEdges() if not e.isSpecial()]
        for edge in valid_edges:
            eid = edge.getID()
            from_node = edge.getFromNode().getID()
            to_node = edge.getToNode().getID()
            length = float(edge.getLength())
            lanes = int(edge.getLaneNumber())
            speed_limit = float(edge.getSpeed())

            r_node = RoadSegmentNode(
                id=eid,
                from_junction=from_node,
                to_junction=to_node,
                length=length,
                lanes=lanes,
                speed_limit=speed_limit,
                current_speed=speed_limit,
                travel_time=length / max(speed_limit, 0.1),
            )
            self.road_segments[eid] = r_node
            self.edge_history[eid] = deque(maxlen=5)
            self.graph.add_node(eid, entity_type="RoadSegment", **r_node.model_dump())

            # Update junction connection registries
            if from_node in self.junctions:
                self.junctions[from_node].outgoing_edges.append(eid)
            if to_node in self.junctions:
                self.junctions[to_node].incoming_edges.append(eid)

            # Relational link: Junction -> ORIGINATES_FROM -> RoadSegment
            self.graph.add_edge(
                from_node, eid,
                key=RelationType.ORIGINATES_FROM.value,
                relation=RelationType.ORIGINATES_FROM.value,
            )
            # Relational link: RoadSegment -> FEEDS_INTO -> Junction
            self.graph.add_edge(
                eid, to_node,
                key=RelationType.FEEDS_INTO.value,
                relation=RelationType.FEEDS_INTO.value,
            )

        # 3. Add Segment-to-Segment connectivity (CONNECTS_TO) & Spatial Adjacency (ADJACENT_TO)
        for eid, r_node in self.road_segments.items():
            to_j = r_node.to_junction
            if to_j in self.junctions:
                # Any segment originating from the junction this segment feeds into is connected
                for next_eid in self.junctions[to_j].outgoing_edges:
                    if next_eid != eid:
                        self.graph.add_edge(
                            eid, next_eid,
                            key=RelationType.CONNECTS_TO.value,
                            relation=RelationType.CONNECTS_TO.value,
                        )

            # Check opposing / adjacent segment (e.g. A0A1 and A1A0)
            opposing_id = f"{r_node.to_junction}{r_node.from_junction}"
            if opposing_id in self.road_segments:
                self.graph.add_edge(
                    eid, opposing_id,
                    key=RelationType.ADJACENT_TO.value,
                    relation=RelationType.ADJACENT_TO.value,
                )

        print(
            f"[DynamicKG] Initialized KG with {len(self.junctions)} Junctions, "
            f"{len(self.road_segments)} RoadSegments, and {self.graph.number_of_edges()} Relations."
        )

    def update_traffic_state(self, timestamp: float, edge_telemetry: Dict[str, Dict[str, float]]):
        """
        Updates the dynamic traffic state of all RoadSegment entities and Junctions
        using real-time metrics extracted from SUMO TraCI.
        """
        self.current_timestamp = timestamp

        for eid, telemetry in edge_telemetry.items():
            if eid not in self.road_segments:
                continue

            r_node = self.road_segments[eid]
            measured_speed = float(telemetry.get("speed", r_node.speed_limit))
            veh_count = int(telemetry.get("vehicle_count", 0))
            occupancy = float(telemetry.get("occupancy", 0.0))
            waiting_time = float(telemetry.get("waiting_time", 0.0))
            queue_len = int(telemetry.get("queue_length", 0))

            # 1. Compute Speed Performance Index (SPI)
            speed_ratio = min(1.0, max(0.0, measured_speed / max(r_node.speed_limit, 0.1)))
            r_node.current_speed = measured_speed
            r_node.speed_ratio = speed_ratio
            r_node.vehicle_count = veh_count
            # Density in vehicles per kilometer
            r_node.density = (veh_count / (r_node.length / 1000.0)) if r_node.length > 0 else 0.0
            r_node.occupancy = occupancy
            r_node.waiting_time = waiting_time
            r_node.queue_length = queue_len
            r_node.travel_time = r_node.length / max(measured_speed, 0.5)

            # 2. Classify Congestion Level
            if speed_ratio < 0.25 or occupancy > 55.0:
                r_node.congestion_level = CongestionLevel.BOTTLENECK
            elif speed_ratio < 0.50 or occupancy > 35.0:
                r_node.congestion_level = CongestionLevel.HEAVY
            elif speed_ratio < 0.75 or occupancy > 15.0:
                r_node.congestion_level = CongestionLevel.MODERATE
            else:
                r_node.congestion_level = CongestionLevel.FREE_FLOW

            # 3. Compute Temporal Trend over sliding window
            history = self.edge_history[eid]
            if len(history) >= 1:
                prev_ratio = history[-1]["speed_ratio"]
                prev_queue = history[-1]["queue_length"]
                delta_ratio = speed_ratio - prev_ratio
                delta_queue = queue_len - prev_queue

                if delta_ratio < -0.15 or delta_queue >= 2:
                    r_node.temporal_trend = TemporalTrend.WORSENING
                elif delta_ratio > 0.15 and delta_queue <= -1:
                    r_node.temporal_trend = TemporalTrend.IMPROVING
                else:
                    r_node.temporal_trend = TemporalTrend.STABLE
            else:
                r_node.temporal_trend = TemporalTrend.STABLE

            history.append({
                "timestamp": timestamp,
                "speed_ratio": speed_ratio,
                "queue_length": queue_len,
            })

            # Update NetworkX node attributes
            self.graph.nodes[eid].update({
                "current_speed": r_node.current_speed,
                "speed_ratio": r_node.speed_ratio,
                "vehicle_count": r_node.vehicle_count,
                "density": r_node.density,
                "occupancy": r_node.occupancy,
                "waiting_time": r_node.waiting_time,
                "queue_length": r_node.queue_length,
                "congestion_level": r_node.congestion_level.value,
                "temporal_trend": r_node.temporal_trend.value,
                "travel_time": r_node.travel_time,
                "last_updated": timestamp,
            })

            # Record snapshot for datasets
            self.snapshot_records.append({
                "timestamp": timestamp,
                "edge_id": eid,
                "from_junction": r_node.from_junction,
                "to_junction": r_node.to_junction,
                "speed": round(r_node.current_speed, 2),
                "speed_ratio": round(r_node.speed_ratio, 3),
                "density": round(r_node.density, 2),
                "occupancy": round(r_node.occupancy, 2),
                "waiting_time": round(r_node.waiting_time, 2),
                "queue_length": r_node.queue_length,
                "congestion_level": r_node.congestion_level.value,
                "temporal_trend": r_node.temporal_trend.value,
                "travel_time": round(r_node.travel_time, 2),
            })

        # 4. Update Junction dynamic metrics by aggregating incoming edges
        for jid, j_node in self.junctions.items():
            total_waiting = 0.0
            total_queue = 0
            for in_eid in j_node.incoming_edges:
                if in_eid in self.road_segments:
                    total_waiting += self.road_segments[in_eid].waiting_time
                    total_queue += self.road_segments[in_eid].queue_length

            j_node.total_waiting_time = total_waiting
            j_node.waiting_vehicles = total_queue
            self.graph.nodes[jid].update({
                "total_waiting_time": total_waiting,
                "waiting_vehicles": total_queue,
                "last_updated": timestamp,
            })

    def export_triples(self, timestamp: Optional[float] = None) -> List[SemanticTriple]:
        """
        Exports the Knowledge Graph into semantic RDF-style triples
        (Subject, Predicate, Object, Timestamp, Properties).
        """
        t = timestamp if timestamp is not None else self.current_timestamp
        triples: List[SemanticTriple] = []

        # 1. Structural topological triples
        for u, v, data in self.graph.edges(data=True):
            rel = data.get("relation", "RELATED_TO")
            triples.append(SemanticTriple(
                subject=str(u),
                predicate=rel,
                object=str(v),
                timestamp=t,
                properties={"type": "topological"}
            ))

        # 2. Dynamic state triples for road segments
        for eid, r_node in self.road_segments.items():
            triples.append(SemanticTriple(
                subject=eid,
                predicate="HAS_CONGESTION_LEVEL",
                object=r_node.congestion_level.value,
                timestamp=t,
                properties={
                    "speed": round(r_node.current_speed, 2),
                    "density": round(r_node.density, 2),
                    "occupancy": round(r_node.occupancy, 2),
                }
            ))
            triples.append(SemanticTriple(
                subject=eid,
                predicate="HAS_TEMPORAL_TREND",
                object=r_node.temporal_trend.value,
                timestamp=t,
                properties={"queue_length": r_node.queue_length}
            ))

        # 3. Dynamic junction queue triples
        for jid, j_node in self.junctions.items():
            if j_node.waiting_vehicles > 0:
                triples.append(SemanticTriple(
                    subject=jid,
                    predicate="HAS_WAITING_QUEUE",
                    object=str(j_node.waiting_vehicles),
                    timestamp=t,
                    properties={"waiting_time": round(j_node.total_waiting_time, 2)}
                ))

        return triples

    def get_congestion_hotspots(self) -> List[Dict[str, Any]]:
        """
        Returns active traffic bottlenecks and high-congestion segments
        for situational awareness and routing penalties.
        """
        hotspots = []
        for eid, r_node in self.road_segments.items():
            if r_node.congestion_level in [CongestionLevel.HEAVY, CongestionLevel.BOTTLENECK]:
                hotspots.append({
                    "edge_id": eid,
                    "from_junction": r_node.from_junction,
                    "to_junction": r_node.to_junction,
                    "congestion_level": r_node.congestion_level.value,
                    "temporal_trend": r_node.temporal_trend.value,
                    "speed": r_node.current_speed,
                    "occupancy": r_node.occupancy,
                    "waiting_time": r_node.waiting_time,
                    "queue_length": r_node.queue_length,
                })
        return sorted(hotspots, key=lambda x: x["waiting_time"], reverse=True)

    def to_cytoscape(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Formats the current Dynamic Knowledge Graph into Cytoscape JSON
        for direct rendering in the web frontend dashboard.
        """
        elements = {"nodes": [], "edges": []}

        # Format Junction and RoadSegment nodes
        for nid, data in self.graph.nodes(data=True):
            etype = data.get("entity_type", "Node")
            elements["nodes"].append({
                "data": {
                    "id": nid,
                    "label": nid,
                    "type": etype,
                    "congestion_level": data.get("congestion_level", "NORMAL"),
                    "temporal_trend": data.get("temporal_trend", "STABLE"),
                    "speed": round(data.get("current_speed", 0.0), 1),
                    "waiting_time": round(data.get("waiting_time", 0.0), 1),
                    "queue_length": data.get("queue_length", 0),
                    "is_tls": data.get("is_tls", False),
                }
            })

        # Format relational edges
        for idx, (u, v, data) in enumerate(self.graph.edges(data=True)):
            elements["edges"].append({
                "data": {
                    "id": f"e_{idx}_{u}_{v}",
                    "source": str(u),
                    "target": str(v),
                    "relation": data.get("relation", "CONNECTS_TO"),
                }
            })

        return elements
