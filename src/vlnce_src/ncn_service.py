"""Run the NCN model on Jetson and report its local decision time."""
import argparse
import json
import socket
import struct
import time
from types import SimpleNamespace

import numpy as np

_LENGTHS = struct.Struct("!III")
_MAX_HEADER = 1024 * 1024
_MAX_FRAME = 8 * 1024 * 1024


def _receive(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise ConnectionError("Incomplete Jetson NCN response or request")
        view = view[count:]
    return data


def _read_message(sock):
    header_size, front_size, down_size = _LENGTHS.unpack(_receive(sock, _LENGTHS.size))
    if header_size > _MAX_HEADER or max(front_size, down_size) > _MAX_FRAME:
        raise ValueError("Oversized NCN message")
    header = json.loads(_receive(sock, header_size))
    frames = [_receive(sock, size) for size in (front_size, down_size)]
    return header, frames


def _json_numpy(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _send_message(sock, header, front=b"", down=b""):
    header_bytes = json.dumps(header, default=_json_numpy, allow_nan=False).encode()
    sock.sendall(_LENGTHS.pack(len(header_bytes), len(front), len(down)))
    sock.sendall(header_bytes)
    if len(front):
        sock.sendall(front)
    if len(down):
        sock.sendall(down)


class JetsonNCNClient:
    def __init__(self, host, port, timeout=120.0):
        self.address = (host, int(port))
        self.timeout = timeout

    def _call(self, header, front=b"", down=b""):
        start = time.perf_counter()
        with socket.create_connection(self.address, timeout=self.timeout) as conn:
            _send_message(conn, header, front, down)
            response, _ = _read_message(conn)
        roundtrip_ms = (time.perf_counter() - start) * 1000.0
        if "error" in response:
            raise RuntimeError(f"Jetson NCN failed: {response['error']}")
        return response, roundtrip_ms

    def check_ready(self):
        if self._call({"command": "health"})[0].get("ready") is not True:
            raise RuntimeError("Jetson NCN service is not ready")

    def act(self, observation, target_position, instruction):
        front, down = (np.ascontiguousarray(observation[key], dtype=np.uint8)
                       for key in ("front_bgr", "down_bgr"))
        response, roundtrip_ms = self._call({
            "command": "act",
            "shapes": [front.shape, down.shape],
            "state": observation["state"],
            "target": target_position,
            "instruction": instruction,
        }, memoryview(front).cast("B"), memoryview(down).cast("B"))
        return response, roundtrip_ms


def _handle(conn, runtime):
    request, frames = _read_message(conn)
    if request["command"] == "health":
        _send_message(conn, {"ready": True})
        return
    if request["command"] != "act":
        raise ValueError("Unknown NCN command")
    start = time.perf_counter()
    front, down = (np.frombuffer(frame, dtype=np.uint8).reshape(shape)
                   for frame, shape in zip(frames, request["shapes"]))
    action, stop, profile, prompt = runtime.act(
        front, down, request["state"], request["target"], request["instruction"],
    )
    _send_message(conn, {
        "action": action, "stop": stop, "prompt": prompt,
        "inference_ms": profile.get("model_inference_latency_ms"),
        "service_ms": (time.perf_counter() - start) * 1000.0,
    })


def main():
    from src.vlnce_src.ncn_runtime import NCNRuntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--client", required=True, help="Allowed evaluator IPv4 address")
    parser.add_argument("--port", required=True, type=int)
    for name in ("text_model_path", "lora_model_path", "mmproj_path", "local_bridge_path"):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    config = parser.parse_args()
    model_config = SimpleNamespace(**{
        "ncn_" + key: value for key, value in vars(config).items() if key.endswith("_path")
    })
    runtime = NCNRuntime(model_config)
    try:
        with socket.create_server((config.bind, config.port)) as server:
            print(f"NCN ready on {config.bind}:{config.port}", flush=True)
            while True:
                conn, peer = server.accept()
                with conn:
                    if peer[0] != config.client:
                        continue
                    conn.settimeout(120)
                    try:
                        _handle(conn, runtime)
                    except Exception as error:
                        print(f"NCN request failed: {error}", flush=True)
                        try:
                            _send_message(conn, {"error": str(error)})
                        except OSError:
                            pass
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
