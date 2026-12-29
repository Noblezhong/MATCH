"""Simulator-side execution of the existing velocity-waypoint control loop.

Fast Eval otherwise magnifies per-command network latency by ClockSpeed. This
service receives a navigation waypoint and returns measured AirSim state and
logical action duration. It owns neither navigation policy nor model inference.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import airsim
import msgpackrpc


class WaypointControlServer:
    def __init__(self, scene_port, scene_count, simulator_tool):
        self.scene_ports = range(scene_port, scene_port + scene_count)
        self.simulator_tool = simulator_tool

    def controller_lane(self):
        return self.scene_ports.start

    def ping(self):
        return True

    def execute_velocity_waypoints(self, encoded):
        payload = json.loads(encoded)
        port = int(payload["scene_port"])
        if port not in self.scene_ports:
            raise ValueError("Scene port does not belong to this simulator lane")
        if not math.isfinite(payload["speedup"]) or payload["speedup"] <= 0:
            raise ValueError("Unsupported Fast Eval speed")
        client = airsim.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=30)
        tool = self.simulator_tool([{"MACHINE_IP": "127.0.0.1", "open_scenes": [str(port)]}],
                                   fast_eval=payload.get("fast_eval", True), fast_eval_speedup=payload["speedup"])
        tool.airsim_clients = [[client]]
        tool.begin_episode_collision_tracking()
        tracker = client._match_collision_trackers[""]
        tracker.restore(payload["collision"])
        state = airsim.KinematicsState()
        incoming = payload["start_state"]
        state.position = airsim.Vector3r(*incoming["position"])
        state.orientation = airsim.Quaternionr(*incoming["orientation"])
        state.linear_velocity = airsim.Vector3r(*incoming["linear_velocity"])
        state.angular_velocity = airsim.Vector3r(*incoming["angular_velocity"])
        try:
            result = tool.move_path_by_velocity_waypoints([[payload["waypoints"]]], [[state]], payload["target_idx"])[0][0]
            if not result["states"] or result["states"][-1]["sensors"]["state"]["timestamp"] == 0:
                raise RuntimeError("Simulator returned no measured waypoint state")
            return json.dumps({"result": result, "collision": tracker.snapshot()})
        finally:
            client.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--scene-port", type=int, required=True)
    parser.add_argument("--scene-count", type=int, default=16)
    parser.add_argument("--project-prefix", type=Path, required=True)
    args = parser.parse_args()
    # The shared AirSim client imports the benchmark logger, which uses CommonArguments.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.argv = [sys.argv[0], "--project_prefix", str(args.project_prefix)]
    os.environ.pop("MATCH_WAYPOINT_CONTROL_PORT", None)
    from airsim_plugin.AirVLNSimulatorClientTool import AirVLNSimulatorClientTool

    server = msgpackrpc.Server(WaypointControlServer(args.scene_port, args.scene_count, AirVLNSimulatorClientTool))
    server.listen(msgpackrpc.Address(args.bind, args.port))
    print(f"Waypoint control available on {args.bind}:{args.port}", flush=True)
    server.start()


if __name__ == "__main__":
    main()
