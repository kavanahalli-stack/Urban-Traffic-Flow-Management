"""
Candidate Route Generator (Objective 3)
Finds alternative topological candidate routes between origin and destination junctions.
"""

from typing import List, Dict, Any, Optional
import networkx as nx


class CandidateRouteGenerator:
    """
    Identifies loopless candidate paths connecting origin and destination junctions.
    """

    def __init__(self, dkg_graph: nx.Graph, road_segments: Dict[str, Any]):
        self.dkg_graph = dkg_graph
        self.road_segments = road_segments

        # Build clean junction-to-junction adjacency graph
        self.junction_graph = nx.DiGraph()
        for eid, rnode in self.road_segments.items():
            self.junction_graph.add_edge(
                rnode.from_junction,
                rnode.to_junction,
                edge_id=eid,
                length=rnode.length,
            )

    def find_candidate_routes(
        self,
        origin: str,
        destination: str,
        max_routes: int = 6,
        max_hops: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Discovers up to `max_routes` distinct simple paths between origin and destination.
        Returns path details including junction sequences and constituent road segment edge IDs.
        """
        if origin not in self.junction_graph:
            raise ValueError(f"Origin junction '{origin}' not found in road network.")
        if destination not in self.junction_graph:
            raise ValueError(f"Destination junction '{destination}' not found in road network.")
        if origin == destination:
            raise ValueError(f"Origin and Destination cannot be identical ('{origin}').")

        if not nx.has_path(self.junction_graph, origin, destination):
            return []

        # Find simple paths ordered by hop length
        paths = []
        try:
            # Shortest simple paths generator
            generator = nx.shortest_simple_paths(self.junction_graph, origin, destination)
            for path in generator:
                if len(path) - 1 > max_hops:
                    break
                paths.append(path)
                if len(paths) >= max_routes:
                    break
        except nx.NetworkXNoPath:
            return []

        # Translate junction sequences to directed edge IDs
        candidates = []
        for idx, j_seq in enumerate(paths, start=1):
            edge_seq = []
            valid_path = True
            for i in range(len(j_seq) - 1):
                u, v = j_seq[i], j_seq[i + 1]
                edge_data = self.junction_graph.get_edge_data(u, v)
                if edge_data and "edge_id" in edge_data:
                    edge_seq.append(edge_data["edge_id"])
                else:
                    valid_path = False
                    break

            if valid_path and edge_seq:
                candidates.append({
                    "route_id": f"Route_{idx}",
                    "junctions": j_seq,
                    "edges": edge_seq,
                })

        return candidates
