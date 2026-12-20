"""Supervise one owned PPO stage and recover its dedicated UE after RPC stalls."""
import argparse
from collections import deque
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--progress", required=True, type=Path)
    parser.add_argument("--stall-seconds", type=int, default=1200)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    args.log.parent.mkdir(parents=True, exist_ok=True)
    failures = deque()
    last_progress = time.monotonic()
    sizes = {}
    offset = 0
    with args.log.open("w") as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                time.sleep(10)
                now = time.monotonic()
                with args.log.open(errors="replace") as stream:
                    stream.seek(offset)
                    while True:
                        line = stream.readline()
                        if not line.endswith("\n"):
                            break
                        offset = stream.tell()
                        if "图片获取错误" in line and "Request timed out" in line:
                            failures.append(now)
                    while failures and now - failures[0] > 180:
                        failures.popleft()
                if len(failures) >= 4:
                    raise TimeoutError("AirSim repeated image API timeouts")
                for path in args.progress.rglob("*.jsonl"):
                    size = path.stat().st_size
                    if sizes.get(path) != size:
                        sizes[path] = size
                        last_progress = now
                if now-last_progress > args.stall_seconds:
                    raise TimeoutError("No navigation progress within stage timeout")
            result = process.returncode
        except TimeoutError as error:
            print(error, flush=True)
            result = 124
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            # This is the port dedicated to the training lane. Never close the
            # other simulator server used by the baseline evaluator.
            from msgpackrpc import Client, Address
            host = os.getenv("SIMULATOR_TOOL_HOST", "192.168.105.18")
            port = int(os.environ["SIMULATOR_TOOL_PORT"])
            rpc = Client(Address(host, port), timeout=50)
            try:
                rpc.call("close_scenes", host)
            finally:
                rpc.close()
    raise SystemExit(result)


if __name__ == "__main__":
    main()
