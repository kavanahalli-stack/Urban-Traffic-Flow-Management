"""
SUMO Simulation Manager via TraCI
Handles starting, stepping, querying, and terminating SUMO simulation sessions.
"""

import os
import sys
from typing import Dict, List, Optional, Any

# Ensure SUMO tools can be imported
if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import traci
import sumolib


class SumoSimulationManager:
    """
    Controls SUMO execution via the Python TraCI client.
    Extracts microscopic edge and vehicle metrics at each simulation step.
    """

    def __init__(self, config_file: str, use_gui: bool = False, step_length: float = 1.0):
        self.config_file = os.path.abspath(config_file)
        self.use_gui = use_gui
        self.step_length = step_length
        self.is_running = False
        self.current_step = 0
        self.net: Optional[sumolib.net.Net] = None
        self.valid_edges: List[str] = []

    def start(self):
        """Starts the SUMO process and initializes the TraCI connection."""
        if self.is_running:
            self.stop()

        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        cmd = [
            sumo_binary,
            "-c", self.config_file,
            "--step-length", str(self.step_length),
            "--no-warnings", "true",
            "--no-step-log", "true",
        ]

        print(f"[SumoManager] Launching {sumo_binary} with config {self.config_file}...")
        traci.start(cmd)
        self.is_running = True
        self.current_step = 0

        # Cache non-internal edges
        all_edges = traci.edge.getIDList()
        self.valid_edges = [e for e in all_edges if not e.startswith(":")]
        print(f"[SumoManager] Connected to TraCI. Tracking {len(self.valid_edges)} valid edges.")

    def step(self) -> float:
        """Advances the simulation by one step and returns the current simulation time."""
        if not self.is_running:
            raise RuntimeError("Simulation is not running. Call start() first.")

        traci.simulationStep()
        self.current_step += 1
        return traci.simulation.getTime()

    def get_edge_telemetry(self) -> Dict[str, Dict[str, float]]:
        """
        Queries microscopic traffic metrics for all monitored road segments:
        - Mean vehicle speed (m/s)
        - Vehicle count
        - Occupancy percentage
        - Accumulated waiting time (s)
        - Halting / queuing vehicle count
        """
        if not self.is_running:
            return {}

        telemetry = {}
        for eid in self.valid_edges:
            speed = traci.edge.getLastStepMeanSpeed(eid)
            veh_count = traci.edge.getLastStepVehicleNumber(eid)
            occupancy = traci.edge.getLastStepOccupancy(eid) * 100.0  # Percentage
            waiting_time = traci.edge.getWaitingTime(eid)
            halting_count = traci.edge.getLastStepHaltingNumber(eid)

            # If edge is empty, default speed to the edge's free flow limit
            if veh_count == 0 and speed < 0.1:
                # Retrieve edge speed limit
                speed = 13.89

            telemetry[eid] = {
                "speed": float(speed),
                "vehicle_count": int(veh_count),
                "occupancy": float(occupancy),
                "waiting_time": float(waiting_time),
                "queue_length": int(halting_count),
            }

        return telemetry

    def get_global_metrics(self) -> Dict[str, Any]:
        """Returns macro-level simulation statistics."""
        if not self.is_running:
            return {}

        sim_time = traci.simulation.getTime()
        loaded = traci.simulation.getLoadedNumber()
        departed = traci.simulation.getDepartedNumber()
        arrived = traci.simulation.getArrivedNumber()
        active = traci.vehicle.getIDCount()

        return {
            "simulation_time": sim_time,
            "step": self.current_step,
            "active_vehicles": active,
            "departed_vehicles": departed,
            "arrived_vehicles": arrived,
        }

    def stop(self):
        """Terminates the SUMO TraCI process."""
        if self.is_running:
            try:
                traci.close()
            except Exception as e:
                print(f"[SumoManager] Warning during TraCI close: {e}")
            self.is_running = False
            print("[SumoManager] Simulation terminated.")
