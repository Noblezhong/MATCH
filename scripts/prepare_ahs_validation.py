"""Resume independent AHS validation without reusing failed episode records."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def write_atomic(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content)
    temp.replace(path)


def valid_records(rows):
    terminal = rows[-1]
    if terminal.get("record_type") != "episode_end":
        return False
    if terminal.get("collision_policy") != "episode_collision_v1":
        return False
    steps = [r["exec_step"] for r in rows if r["record_type"] == "execution"]
    if steps != list(range(1, terminal["control_steps"] + 1)):
        return False
    return all(r["result_ready_logical_ms"] <= r["result_applied_logical_ms"] + 0.001
               for r in rows if "result_applied_logical_ms" in r)


def collect(directory, expected):
    completed = {}
    for path in sorted(directory.glob("*.jsonl")):
        pending = defaultdict(list)
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                uid = row["seq_names"][0]
                if uid not in expected:
                    raise ValueError(f"Unexpected validation episode {uid}")
                if row["record_type"] == "episode_network" or (row["record_type"] == "request" and row.get("request_id") == 0):
                    # Preserve episode_network provenance when the first request is logged.
                    previous = pending[uid]
                    if row["record_type"] == "episode_network" or any(r["record_type"] != "episode_network" for r in previous):
                        previous.clear()
                pending[uid].append(row)
                if row["record_type"] == "episode_end":
                    records = pending.pop(uid)
                    if valid_records(records):
                        completed.setdefault(uid, records)
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    segments = root/"segments"
    segments.mkdir(exist_ok=True)
    canonical = root/"validation.jsonl"
    # Preserve the original validation file produced before segmented logging.
    if canonical.is_file() and not (root/"validation_resume.json").exists():
        original = segments/"legacy_first_attempt.jsonl"
        if original.exists():
            raise RuntimeError("Legacy validation archive already exists")
        canonical.rename(original)
    frames = json.loads(args.index.read_text())
    expected = {Path(r["json"]).parent.name for r in frames}
    completed = collect(segments, expected)
    missing = expected - set(completed)
    write_atomic(root/"pending_index.json", json.dumps([r for r in frames if Path(r["json"]).parent.name in missing]))
    write_atomic(canonical, "".join(json.dumps(r) + "\n" for uid in sorted(completed) for r in completed[uid]))
    status = dict(completed=len(completed), expected=len(expected), missing=sorted(missing))
    write_atomic(root/"validation_resume.json", json.dumps(status,indent=2)+"\n")
    print(len(missing))


if __name__ == "__main__":
    main()
