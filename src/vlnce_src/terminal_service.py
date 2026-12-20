"""Jetson-side waypoint buffer, scheduling and optional trajectory inference."""
import argparse
import os
import random
import socket
import time
from types import SimpleNamespace

import numpy as np

from src.vlnce_src.ncn_service import JetsonNCNClient, _read_message, _send_message


def rule_decision(remaining, drift, consumed):
    reason = "buffer_empty" if remaining == 0 else "buffer_low" if remaining == 3 and consumed else None
    return reason, remaining > 0 and float(drift) < 3.0


def random_decision(rng, remaining):
    action = rng.choice(("CONTINUE_ONLY", "CONTINUE_AND_REQUEST", "STOP_ONLY", "STOP_AND_REQUEST"))
    move = action.startswith("CONTINUE") and remaining > 0
    return dict(action=action, request="REQUEST" in action, move=move, idle_ms=0 if move else 1000)


def ahs_action_mask(remaining, inflight):
    # Action ordering is shared with the deployed MATCH scheduler.
    return [not inflight, True, remaining > 0 and not inflight, remaining > 0]


class TerminalSession:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.points = []
        self.consumed = 0

    def replace(self, points, preserve_consumed=False):
        self.points = [list(point) for point in points]
        if not preserve_consumed:
            self.consumed = 0

    def handle(self, request):
        command = request["command"]
        if command == "replace":
            self.replace(request["points"], request.get("preserve_consumed", False))
            return {}
        if command == "take":
            if not self.points:
                raise ValueError("Waypoint buffer is empty")
            self.consumed += 1
            return {"point": self.points.pop(0)}
        if command == "remaining_points":
            return {"points": self.points}
        if command == "random":
            return random_decision(self.rng, len(self.points))
        if command == "rule":
            reason, move = rule_decision(len(self.points), request["drift"], self.consumed > 0)
            return {"reason": reason, "move": move}
        raise ValueError(f"Unknown terminal action {command}")


class TerminalClient(JetsonNCNClient):
    def call(self, command, **fields):
        response, wall_ms = self._call(dict(command=command, **fields))
        return response, wall_ms

    def predict(self, observation, deterministic=True, action_masks=None):
        response, wall_ms = self.call("predict", observation=observation, mask=action_masks)
        self.last_policy_ms = response["service_ms"]
        self.last_policy_transport_ms = max(0., wall_ms - self.last_policy_ms)
        return response["action"], None

    def trajectory(self, front_rgb, local_target, position, rotation):
        front = np.ascontiguousarray(front_rgb, dtype=np.uint8)
        response, wall = self._call(dict(command="trajectory", shape=front.shape,
                                         target=local_target, position=position, rotation=rotation),
                                    memoryview(front).cast("B"))
        return np.asarray(response["points"]), response["service_ms"], wall

    def correct_trajectory(self, front_rgb, position, rotation, coarse_goal, coarse_local,
                           observation_pose):
        front = np.ascontiguousarray(front_rgb, dtype=np.uint8)
        response, wall = self._call(dict(command="correct_trajectory", shape=front.shape,
                                         position=position, rotation=rotation,
                                         coarse_goal=coarse_goal, coarse_local=coarse_local,
                                         observation_pose=observation_pose),
                                    memoryview(front).cast("B"))
        return np.asarray(response["points"]), response["profile"], response["service_ms"], wall



class WaypointBuffer:
    """The terminal owns points; the evaluator only caches the returned count."""
    def __init__(self, client, clock, session, seed):
        self.client = client
        self.clock = clock
        self.session = session
        self.local = TerminalSession(seed) if client is None else None
        self.remaining = self.consumed = 0
        if self.client is not None:
            self._call("reset", seed=seed)

    def _call(self, command, **fields):
        request = dict(command=command, **fields)
        if self.client is None:
            assert self.local is not None
            response = self.local.handle(request)
            response.update(remaining=len(self.local.points), consumed=self.local.consumed)
        else:
            response, wall = self.client.call(command, session=self.session, **fields)
            service = response.get("service_ms", 0.0)
            self.clock.exclude_wall_time(max(0., wall - service))
            # Actual terminal scheduling time is part of navigation time.
            self.clock.advance_blocking(service)
        self.remaining = response["remaining"]
        self.consumed = response["consumed"]
        return response

    def replace(self, points, preserve_consumed=False):
        self._call("replace", points=points, preserve_consumed=preserve_consumed)

    def take(self):
        return self._call("take")["point"]

    def remaining_points(self):
        return self._call("remaining_points")["points"]

    def random_decision(self):
        return SimpleNamespace(**self._call("random"))

    def rule_decision(self, drift):
        reply = self._call("rule", drift=drift)
        return reply["reason"], reply["move"]

    def close(self):
        if self.client is not None:
            self.client.call("close", session=self.session)


def connect_terminal():
    host = os.getenv("MATCH_TERMINAL_HOST")
    if not host:
        return None
    client = TerminalClient(host, int(os.getenv("MATCH_TERMINAL_PORT", "29121")))
    client.check_ready()
    return client


def serve(config):
    model = None
    if config.traj_model_path:
        from src.model_wrapper.edge_traj_dnn import EdgeDNNModelWrapper
        model = EdgeDNNModelWrapper(config, None)
    policy = None
    if config.scheduler_model_path:
        from sb3_contrib import MaskablePPO
        policy = MaskablePPO.load(config.scheduler_model_path, device="cpu")
        if getattr(policy, "ahs_state_version", None) != 2:
            raise ValueError("AHS checkpoint must use the current state contract")
    sessions = {}
    with socket.create_server((config.bind, config.port)) as server:
        print(f"Terminal ready on {config.bind}:{config.port}, trajectory={model is not None}", flush=True)
        while True:
            conn, peer = server.accept()
            with conn:
                if peer[0] not in config.client:
                    continue
                conn.settimeout(120)
                try:
                    request, frames = _read_message(conn)
                    start = time.perf_counter()
                    command = request["command"]
                    if command == "health":
                        response = {"ready": True, "trajectory": model is not None}
                    elif command == "predict":
                        mask = request["mask"]
                        if policy is not None:
                            selected, _ = policy.predict(np.asarray(request["observation"], dtype=np.float32),
                                                         action_masks=np.asarray(mask), deterministic=True)
                            action = int(selected)
                        elif config.smoke_policy:
                            # Deterministic exercise policy for deployment tests only.
                            order = (2, 0, 3, 1) if request["observation"][0] <= 3.0 / 7 else (3, 2, 0, 1)
                            action = next(i for i in order if mask[i])
                        else:
                            raise RuntimeError("No AHS policy loaded")
                        response = {"action": action}
                    elif command in ("trajectory", "correct_trajectory"):
                        if model is None:
                            raise RuntimeError("Trajectory model not enabled on this terminal")
                        rgb = np.frombuffer(frames[0], dtype=np.uint8).reshape(request["shape"]).copy()
                        pose = dict(sensors=dict(state=dict(position=request["position"]),
                                                 imu=dict(rotation=request["rotation"])), rgb=[rgb])
                        if command == "trajectory":
                            points, _ = model.run_traj_from_local_targets([[pose]], [request["target"]])
                            response = {"points": points[0]}
                        else:
                            points, profile = model.run_trajcorr_from_world_goal(
                                [[pose]], [request["coarse_goal"]], [request["coarse_local"]],
                                [request["observation_pose"]])
                            response = {"points": points[0], "profile": profile}
                    else:
                        session = request["session"]
                        key = (peer[0], session)
                        if command == "reset":
                            sessions[key] = TerminalSession(request["seed"])
                            response = {}
                        elif command == "close":
                            sessions.pop(key, None)
                            response = {}
                        else:
                            response = sessions[key].handle(request)
                        current = sessions.get(key)
                        response.update(remaining=len(current.points) if current else 0,
                                        consumed=current.consumed if current else 0)
                    response["service_ms"] = (time.perf_counter() - start) * 1000
                    _send_message(conn, response)
                except Exception as error:
                    print(f"Terminal error: {error}", flush=True)
                    try:
                        _send_message(conn, {"error": str(error)})
                    except OSError:
                        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--client", required=True, action="append")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--traj-model-path")
    parser.add_argument("--vision-tower")
    parser.add_argument("--image-processor")
    parser.add_argument("--scheduler-model-path")
    parser.add_argument("--smoke-policy", action="store_true")
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
