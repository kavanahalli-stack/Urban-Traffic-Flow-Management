"""
Traffic Demand Generator for SUMO Simulation
Generates realistic dynamic traffic demand with multiple flow phases:
- Free flow (warmup)
- Peak congestion (surge on central corridors)
- Dissipation and recovery
"""

import os
import sys
import random
import xml.etree.ElementTree as ET

# Ensure SUMO tools can be imported
if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib


def generate_traffic_demand(
    net_file: str,
    output_route_file: str,
    total_vehicles: int = 500,
    sim_duration: int = 600,
    seed: int = 42,
):
    random.seed(seed)
    net = sumolib.net.readNet(net_file)

    # Filter out internal junction edges
    valid_edges = [e for e in net.getEdges() if not e.isSpecial()]
    edge_ids = [e.getID() for e in valid_edges]

    # Identify boundary edges for realistic origin-destination flows
    # Outgoing boundary edges and incoming boundary edges
    incoming_edges = []
    outgoing_edges = []
    corridor_edges = []

    for edge in valid_edges:
        from_node = edge.getFromNode().getID()
        to_node = edge.getToNode().getID()
        eid = edge.getID()

        if any(b in from_node for b in ["bottom", "top", "left", "right"]):
            incoming_edges.append(eid)
        elif any(b in to_node for b in ["bottom", "top", "left", "right"]):
            outgoing_edges.append(eid)
        else:
            corridor_edges.append(eid)

    print(f"Total valid edges: {len(edge_ids)}")
    print(f"Boundary incoming: {len(incoming_edges)}, Boundary outgoing: {len(outgoing_edges)}, Internal corridors: {len(corridor_edges)}")

    root = ET.Element("routes")

    # Define vehicle types
    # Standard passenger car
    vtype_car = ET.SubElement(
        root,
        "vType",
        id="car",
        accel="2.6",
        decel="4.5",
        sigma="0.5",
        length="5.0",
        minGap="2.5",
        maxSpeed="13.89",
    )
    # Heavy vehicle / bus
    vtype_bus = ET.SubElement(
        root,
        "vType",
        id="bus",
        accel="1.5",
        decel="3.5",
        sigma="0.3",
        length="12.0",
        minGap="3.0",
        maxSpeed="10.0",
    )

    # Generate trips with dynamic departure schedule
    veh_count = 0
    # Phase 1: 0 - 150s (Low density, 80 vehicles)
    # Phase 2: 150 - 380s (Peak surge, 320 vehicles concentrating on central corridors)
    # Phase 3: 380 - 600s (Recovery, 100 vehicles)

    phases = [
        (0, 150, int(total_vehicles * 0.18)),
        (150, 380, int(total_vehicles * 0.64)),
        (380, sim_duration, int(total_vehicles * 0.18)),
    ]

    for p_start, p_end, p_count in phases:
        depart_times = sorted([round(random.uniform(p_start, p_end), 1) for _ in range(p_count)])
        is_peak = (p_start == 150)

        for depart in depart_times:
            # In peak phase, concentrate trips toward central nodes (B0, B1, B2)
            if is_peak and random.random() < 0.75:
                # Pick origins from left/bottom entering edges
                cand_from = [e for e in incoming_edges if "left" in e or "bottom" in e]
                cand_to = [e for e in outgoing_edges if "right" in e or "top" in e]
                from_edge = random.choice(cand_from if cand_from else edge_ids)
                to_edge = random.choice(cand_to if cand_to else edge_ids)
            else:
                from_edge = random.choice(incoming_edges if incoming_edges else edge_ids)
                to_edge = random.choice(outgoing_edges if outgoing_edges else edge_ids)

            if from_edge == to_edge:
                to_edge = random.choice([e for e in edge_ids if e != from_edge])

            vtype = "bus" if random.random() < 0.08 else "car"

            trip = ET.SubElement(
                root,
                "trip",
                id=f"veh_{veh_count}",
                type=vtype,
                depart=str(depart),
                departLane="best",
                departSpeed="max",
                from_=from_edge,
                to=to_edge,
            )
            # Tag name correction for 'from' attribute
            trip.set("from", from_edge)
            del trip.attrib["from_"]

            veh_count += 1

    # Write formatted XML
    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ", level=0)
    os.makedirs(os.path.dirname(output_route_file), exist_ok=True)
    tree.write(output_route_file, encoding="utf-8", xml_declaration=True)

    print(f"Generated {veh_count} trips saved to {output_route_file}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    net_path = os.path.join(base_dir, "simulation", "network", "urban_network.net.xml")
    route_path = os.path.join(base_dir, "simulation", "routes", "traffic.rou.xml")
    generate_traffic_demand(net_path, route_path)
