"""Run and verify a resumable queue of Seen284 baseline evaluations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

from msgpackrpc import Address, Client

REPO = Path(__file__).resolve().parents[1]
ENTRIES = {
    "stopgo": ("eval.sh", "stop_go"),
    "continuous": ("continue_eval.sh", "continuous_only_n5"),
    "random": ("random_eval.sh", "random"),
    "rule": ("rule_eval.sh", "rule_based"),
}


def write_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode_id(item):
    return Path(item["json"]).parent.name


def read_profiles(directory):
    done = {}
    for profile in sorted((directory/"profile_logs").glob("*.jsonl")):
        pending = {}
        with profile.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                uid = row["seq_names"][0]
                records = pending.setdefault(uid, [])
                if row["record_type"] == "request" and row.get("request_id") == 0:
                    records.clear()
                records.append(row)
                if row["record_type"] == "episode_end":
                    if uid in done:
                        raise RuntimeError(f"Duplicate terminal {uid}")
                    done[uid] = records
                    pending.pop(uid)
    return done


def update_terminal_ids(directory, offsets, seen):
    progressed = False
    for profile in (directory/"profile_logs").glob("*.jsonl"):
        with profile.open() as f:
            f.seek(offsets.get(profile, 0))
            while True:
                line = f.readline()
                if not line.endswith("\n"):
                    break
                offsets[profile] = f.tell()
                if '"execution"' in line or '"episode_end"' in line:
                    row = json.loads(line)
                    if row["record_type"] == "execution":
                        progressed = True
                    elif row["record_type"] == "episode_end":
                        seen.add(row["seq_names"][0])
                        progressed = True
    return len(seen), progressed


def validate(records, mode):
    end = records[-1]
    if not end["fast_eval"] or end["fast_eval_speedup"] != 10:
        raise ValueError("Incorrect Fast Eval mode")
    if end["collision_policy"] != "episode_collision_v1":
        raise ValueError("Unexpected collision policy")
    steps = [r["exec_step"] for r in records if r["record_type"] == "execution"]
    if steps != list(range(1, end["control_steps"] + 1)):
        raise ValueError("Inconsistent control steps")
    for r in records:
        if r["record_type"] == "execution":
            if r["action_end_logical_ms"] < r["action_start_logical_ms"]:
                raise ValueError("Invalid logical action interval")
        if r["record_type"] == "decision" and "result_applied_logical_ms" in r:
            if r["result_ready_logical_ms"] > r["result_applied_logical_ms"] + 0.001:
                raise ValueError("Premature buffer update")
        if mode == "continuous" and r.get("request_reason") == "periodic":
            if not r["submitted_after_exec_step"] or r["submitted_after_exec_step"] % 5:
                raise ValueError("Incorrect N=5 request boundary")
    if end["trajectory_length_m"] < 0 or end["logical_elapsed_ms"] < 0:
        raise ValueError("Invalid terminal metrics")


def close_ue(config):
    rpc = Client(Address(config.sim_host, config.sim_port), timeout=40)
    try:
        rpc.call("close_scenes", config.sim_host)
    finally:
        rpc.close()


def command(config, mode, destination, index):
    dino = REPO/"src/model_wrapper/utils/GroundingDINO"
    model, dataset = config.model, config.dataset
    return ["bash", str(REPO/"scripts"/ENTRIES[mode][0]),
            "--simulator_tool_host", config.sim_host, "--simulator_tool_port", str(config.sim_port),
            "--DDP_MASTER_PORT", str(config.ddp_port), "--dataset_path", str(dataset),
            "--eval_json_path", str(index), "--eval_save_path", str(destination),
            "--comm_trace_csv_path", str(config.trace), "--fast_eval", "True", "--fast_eval_speedup", "10",
            "--max_control_steps", "1000", "--chunk_waypoints", "5", "--random_seed", str(config.random_seed),
            "--map_spawn_area_json_path", str(dataset/"data/meta/map_spawnarea_info.json"),
            "--object_name_json_path", str(dataset/"data/meta/object_description.json"),
            "--model_path", str(model/"work_dirs/llama-uav-7b"),
            "--model_base", str(model/"model_zoo/vicuna-7b-v1.5"),
            "--vision_tower", str(model/"model_zoo/LAVIS/eva_vit_g.pth"),
            "--image_processor", str(model/"llamavid/processor/clip-patch14-224"),
            "--traj_model_path", str(model/"work_dirs/traveluav-traj-model"),
            "--groundingdino_config", str(dino/"groundingdino/config/GroundingDINO_SwinT_OGC.py"),
            "--groundingdino_model_path", str(dino/"groundingdino_swint_ogc.pth"),
            "--project_prefix", str(config.scratch)]


def process_mode(config, mode, rows, revision):
    dest = config.output/f"eval_{ENTRIES[mode][1]}_seen284_{config.tag}_fastx10"
    dest.mkdir(exist_ok=True)
    inputs, logs = dest/"inputs", dest/"logs"
    inputs.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    original = inputs/"eval_index.json"
    record = dict(commit=revision, method=mode, dataset_sha256=sha(config.index),
                  trace_sha256=sha(config.trace), terminal_host=os.environ.get("MATCH_TERMINAL_HOST"),
                  terminal_port=os.environ.get("MATCH_TERMINAL_PORT"), sim_host=config.sim_host,
                  sim_port=config.sim_port, random_seed=config.random_seed, expected=284)
    if os.environ.get("MATCH_WAYPOINT_CONTROL_PORT"):
        record["waypoint_control_port"] = os.environ["MATCH_WAYPOINT_CONTROL_PORT"]
    existing = dest/"run_config.json"
    if existing.exists() and json.loads(existing.read_text()) != record:
        raise RuntimeError(f"Cannot resume run with different config: {dest}")
    write_json(existing, record)
    shutil.copyfile(config.index, original)
    expected = {episode_id(r) for r in rows}
    for attempt in range(config.retries):
        valid = read_profiles(dest)
        if set(valid) - expected:
            raise ValueError("Unexpected episode IDs")
        missing = expected - valid.keys()
        if not missing:
            break
        for uid in missing:
            for prefix in ("", "success_", "oracle_"):
                partial = dest/(prefix + uid)
                if partial.is_dir():
                    archive = dest/"incomplete_attempts"/str(time.time_ns())
                    archive.mkdir(parents=True)
                    partial.rename(archive/partial.name)
        subset = inputs/f"pending_{time.time_ns()}.json"
        write_json(subset, [r for r in rows if episode_id(r) in missing])
        args = command(config, mode, dest, subset)
        last_count, last_change = len(valid), time.monotonic()
        offsets, seen = {}, set(valid)
        write_json(config.scratch/"status.json", dict(state="running", method=mode,
                   completed=last_count, expected=284, destination=str(dest)))
        with (logs/f"attempt_{time.time_ns()}.log").open("w") as log:
            p = subprocess.Popen(args, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                while p.poll() is None:
                    time.sleep(15)
                    count, progressed = update_terminal_ids(dest, offsets, seen)
                    if progressed:
                        last_change = time.monotonic()
                    if count != last_count:
                        last_count = count
                        write_json(config.scratch/"status.json", dict(state="running", method=mode,
                                   completed=count, expected=284, destination=str(dest)))
                    if time.monotonic() - last_change > config.stall_timeout:
                        raise TimeoutError(f"{mode} stopped progressing")
            except TimeoutError as error:
                print(str(error), flush=True)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
                    try:
                        p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait()
                close_ue(config)
    valid = read_profiles(dest)
    if set(valid) != expected:
        raise RuntimeError(f"{mode} incomplete: {len(valid)}/284")
    verified = dest/"valid_records.jsonl"
    with verified.open("w") as f:
        for uid, records in sorted(valid.items()):
            validate(records, mode)
            for row in records:
                f.write(json.dumps(row) + "\n")
    subprocess.run([sys.executable, str(REPO/"scripts/compute_metrics.py"),
                    "--input", str(verified), "--eval-dir", str(dest),
                    "--method", mode, "--expected-episodes", "284",
                    "--output", str(dest/"combined_metrics.json")], check=True)
    write_json(dest/"validation.json", dict(episodes=284, passed=True, revision=revision))
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--sim-host", default="192.168.105.18")
    parser.add_argument("--sim-port", required=True, type=int)
    parser.add_argument("--ddp-port", default=20011, type=int)
    parser.add_argument("--random-seed", default=0, type=int)
    parser.add_argument("--retries", default=4, type=int)
    parser.add_argument("--stall-timeout", default=2700, type=int)
    parser.add_argument("--methods", nargs="+", default=list(ENTRIES), choices=ENTRIES)
    parser.add_argument("--index", type=Path, default=REPO/"eval_subsets/seen_valset_stratified284_seed20261117.json")
    parser.add_argument("--trace", type=Path, default=REPO/"bandwidth/ucc4g_bandwidth_trace.csv")
    config = parser.parse_args()
    config.scratch.mkdir(parents=True, exist_ok=True)
    source = subprocess.check_output(["findmnt", "-rn", "-M", str(config.output), "-o", "SOURCE"], text=True).strip()
    if source != f"zt@{config.sim_host}:/HDD1/code/R1_new_experiment":
        raise RuntimeError(f"Formal output mount has unexpected source: {source}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=REPO, check=True)
    socket.create_connection((config.sim_host, config.sim_port), timeout=8).close()
    if not os.getenv("MATCH_TERMINAL_HOST"):
        raise RuntimeError("Missing terminal service configuration")
    rows = json.loads(config.index.read_text())
    if len({episode_id(row) for row in rows}) != 284:
        raise ValueError("Expected Seen284")
    finished = {}
    for mode in config.methods:
        finished[mode] = str(process_mode(config, mode, rows, revision))
    write_json(config.scratch/"status.json", dict(state="complete", results=finished))


if __name__ == "__main__":
    main()
