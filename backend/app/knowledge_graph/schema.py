"""
Dynamic Knowledge Graph Schema Definition
Defines entities, relations, and dynamic traffic attributes for Objective 1.
"""

from enum import Enum
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class CongestionLevel(str, Enum):
    """Categorical classification of traffic congestion based on Speed Performance Index (SPI)."""
    FREE_FLOW = "FREE_FLOW"    # SPI >= 75%
    MODERATE = "MODERATE"      # 50% <= SPI < 75%
    HEAVY = "HEAVY"            # 25% <= SPI < 50%
    BOTTLENECK = "BOTTLENECK"  # SPI < 25% or Occupancy > 60%


class TemporalTrend(str, Enum):
    """Directional trend of traffic condition over a sliding temporal window."""
    IMPROVING = "IMPROVING"    # Speeds increasing, queue clearing
    WORSENING = "WORSENING"    # Speeds decreasing, queue building
    STABLE = "STABLE"          # Metrics relatively constant


class RelationType(str, Enum):
    """Semantic relations connecting traffic entities in the Knowledge Graph."""
    CONNECTS_TO = "CONNECTS_TO"        # RoadSegment -> RoadSegment
    FEEDS_INTO = "FEEDS_INTO"          # RoadSegment -> Junction
    ORIGINATES_FROM = "ORIGINATES_FROM"# Junction -> RoadSegment
    ADJACENT_TO = "ADJACENT_TO"        # RoadSegment <-> RoadSegment (parallel/opposing)
    HAS_STATE = "HAS_STATE"            # Entity -> DynamicTrafficState


class JunctionNode(BaseModel):
    """Represents an intersection / junction entity in the road network."""
    id: str
    type: str = "priority"             # e.g., traffic_light, priority, roundabout
    x: float = 0.0
    y: float = 0.0
    is_tls: bool = False
    incoming_edges: List[str] = Field(default_factory=list)
    outgoing_edges: List[str] = Field(default_factory=list)
    # Dynamic metrics
    waiting_vehicles: int = 0
    total_waiting_time: float = 0.0


class RoadSegmentNode(BaseModel):
    """Represents a directed roadway edge entity."""
    id: str
    from_junction: str
    to_junction: str
    length: float                      # Meters
    lanes: int                         # Lane count
    speed_limit: float                 # m/s (free flow speed)
    # Dynamic properties updated via SUMO TraCI
    current_speed: float = 0.0         # m/s
    speed_ratio: float = 1.0           # current_speed / speed_limit
    vehicle_count: int = 0
    density: float = 0.0               # Vehicles per km
    occupancy: float = 0.0             # 0.0 - 100.0%
    waiting_time: float = 0.0          # Seconds
    queue_length: int = 0              # Halted vehicles
    congestion_level: CongestionLevel = CongestionLevel.FREE_FLOW
    temporal_trend: TemporalTrend = TemporalTrend.STABLE
    travel_time: float = 0.0           # Observed travel time (seconds)


class SemanticTriple(BaseModel):
    """RDF-style triple representation for Knowledge Graph queries and exports."""
    subject: str
    predicate: str
    object: str
    timestamp: float
    properties: Dict[str, Any] = Field(default_factory=dict)
