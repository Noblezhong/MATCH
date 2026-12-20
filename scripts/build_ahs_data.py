#!/usr/bin/env python3
"""Build reproducible, mutually exclusive AHS navigation and network pools."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
import math
from pathlib import Path
import random
from statistics import median
from zipfile import ZipFile

TEST_SOURCES = {
    "B_2018.01.19_07.31.48.csv": "Normal",
    "A_2017.12.11_13.53.01.csv": "Moderate",
    "A_2017.12.09_12.51.07.csv": "Low",
    "A_2017.12.11_15.04.57.csv": "Outage",
}
CONDITIONS = ("Normal", "Moderate", "Low", "Outage")
TIME_FORMAT = "%Y.%m.%d_%H.%M.%S"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def grouped_frames(path):
    groups = defaultdict(list)
    for item in read_json(path):
        groups[Path(item["json"]).parent.name].append(item)
    return groups


def split_navigation(root, ue_root, destination, seed):
    index = root / "data/uav_dataset"
    train = grouped_frames(index / "trainset.json")
    seen = set(grouped_frames(index / "seen_valset.json"))
    unseen = set(grouped_frames(index / "unseen_valset.json"))
    if len(train) != 7922 or set(train) & (seen | unseen):
        raise ValueError("Unexpected Train count or split leakage")

    spawn_config = read_json(root / "data/meta/map_spawnarea_info.json")
    scenes = defaultdict(list)
    for uuid, frames in sorted(train.items()):
        paths = {item["json"] for item in frames}
        if len(paths) != 1:
            raise ValueError(f"Ambiguous trajectory reference for {uuid}")
        path = root / paths.pop()
        if not path.with_name("mark.json").is_file():
            raise FileNotFoundError(path.with_name("mark.json"))
        positions = [item["position"] for item in read_json(path)["trajectory_raw_detailed"]]
        length = sum(math.dist(a, b) for a, b in zip(positions, positions[1:]))
        scene = path.parent.parent.name
        scenes[scene].append({"uuid": uuid, "scene": scene, "length_m": length})

    rng = random.Random(seed)
    selected = set()
    records = []
    for scene, entries in sorted(scenes.items()):
        entries.sort(key=lambda row: (row["length_m"], row["uuid"]))
        n = len(entries)
        sizes = [n // 3 + (j < n % 3) for j in range(3)]
        offset = 0
        if scene.startswith("Carla_Town"):
            launch = ue_root / "carla_town_envs" / scene.removeprefix("Carla_") / "LinuxNoEditor/CarlaUE4.sh"
        else:
            launch = ue_root / "closeloop_envs" / (scene + ".sh")
            if not launch.is_file():
                launch = ue_root / scene / (scene + ".sh")
        for band, count in zip(("short", "medium", "long"), sizes):
            cohort = entries[offset:offset + count]
            offset += count
            selected.update(row["uuid"] for row in rng.sample(cohort, 2))
            for row in cohort:
                row.update(length_band=band, has_ue=launch.is_file(), has_spawn_config=scene in spawn_config)
                records.append(row)
    for row in records:
        row["split"] = "validation" if row["uuid"] in selected else "train"
        row["online_ready"] = row["has_ue"] and row["has_spawn_config"]

    for split in ("train", "validation"):
        for ready_only in (False, True):
            uuids = {r["uuid"] for r in records if r["split"] == split and (r["online_ready"] or not ready_only)}
            name = split + ("_online" if ready_only else "") + ".json"
            write_json(destination / name, [frame for uuid, entries in train.items() if uuid in uuids for frame in entries])
    manifest = {
        "seed": seed,
        "index_hashes": {name: sha256(index / name) for name in ("trainset.json", "seen_valset.json", "unseen_valset.json")},
        "episodes": records,
        "counts": dict(Counter(r["split"] for r in records)),
        "online_counts": dict(Counter(r["split"] for r in records if r["online_ready"])),
        "excluded_online_scenes": sorted({r["scene"] for r in records if not r["online_ready"]}),
    }
    write_json(destination / "navigation_manifest.json", manifest)
    return manifest


def replay_samples(data):
    """Keep measured zero throughput; hold the most recent sample across missing seconds."""
    measured = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        try:
            t = datetime.strptime(row["Timestamp"], TIME_FORMAT)
            bitrate = float(row["DL_bitrate"])
        except (ValueError, KeyError):
            continue
        if math.isfinite(bitrate) and bitrate >= 0:
            measured[t] = bitrate
    if not measured:
        raise ValueError("Empty trace")
    first, last = min(measured), max(measured)
    elapsed = int((last - first).total_seconds())
    samples = []
    value = measured[first]
    for second in range(elapsed + 1):
        timestamp = first + timedelta(seconds=second)
        value = measured.get(timestamp, value)
        samples.append((timestamp.strftime(TIME_FORMAT), value))
    return samples, len(measured)


def classify(samples):
    max_zero = zero = 0
    for _, value in samples:
        zero = zero + 1 if value == 0 else 0
        max_zero = max(max_zero, zero)
    med = median(value for _, value in samples) / 1000
    condition = "Outage" if max_zero >= 20 else "Normal" if med >= 15 else "Moderate" if med >= 5 else "Low"
    return condition, med, max_zero


def split_network(archive, destination, seed):
    traces = destination / "traces"
    traces.mkdir()
    records = []
    with ZipFile(archive) as zip_file:
        members = sorted(n for n in zip_file.namelist() if n.startswith("Dataset/car/") and n.endswith(".csv"))
        if len(members) != 53:
            raise ValueError(f"Expected 53 car traces, got {len(members)}")
        for member in members:
            data = zip_file.read(member)
            samples, measured = replay_samples(data)
            name = Path(member).name
            condition, med, longest_zero = classify(samples)
            record = dict(source=member, source_sha256=hashlib.sha256(data).hexdigest(),
                          condition=condition, median_mbps=med, longest_zero_seconds=longest_zero,
                          measured_seconds=measured, replay_seconds=len(samples))
            if name in TEST_SOURCES:
                if condition != TEST_SOURCES[name]:
                    raise ValueError(f"Reserved trace classification changed: {name}, {condition}")
                record["split"] = "test"
            else:
                with (traces / name).open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["step", "timestamp", "bandwidth_kbps_raw", "bandwidth_bps", "bandwidth_mbps"])
                    for step, (timestamp, value) in enumerate(samples):
                        writer.writerow([step, timestamp, value, value * 1000, value / 1000])
                record["trace_file"] = f"traces/{name}"
                record["trace_sha256"] = sha256(traces / name)
            records.append(record)
    rng = random.Random(seed)
    for condition in CONDITIONS:
        pool = [r for r in records if r["condition"] == condition and r.get("split") != "test"]
        validation = {r["source"] for r in rng.sample(pool, 2)}
        for row in pool:
            row["split"] = "validation" if row["source"] in validation else "train"
    counts = {c: dict(Counter(r["split"] for r in records if r["condition"] == c)) for c in CONDITIONS}
    write_json(destination / "network_manifest.json", dict(seed=seed, archive_sha256=sha256(archive), counts=counts, traces=records))
    return records, counts


def pair_validation(navigation, network, destination, seed):
    rng = random.Random(seed)
    # Balance network conditions across navigation scenes and length bands.
    episodes = [r for r in navigation["episodes"] if r["split"] == "validation"]
    rng.shuffle(episodes)
    episodes.sort(key=lambda row: not row["online_ready"])
    pairs = []
    for i, row in enumerate(episodes):
        condition = CONDITIONS[i % len(CONDITIONS)]
        pool = [r for r in network if r["condition"] == condition and r["split"] == "validation"]
        trace = rng.choice(pool)
        pairs.append(dict(uuid=row["uuid"], scene=row["scene"], length_band=row["length_band"],
                          online_ready=row["online_ready"], condition=condition, trace_file=trace["trace_file"],
                          start_second=rng.randrange(trace["replay_seconds"])))
    write_json(destination / "validation_pairs.json", pairs)
    return dict(Counter(r["condition"] for r in pairs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--ue-root", required=True, type=Path)
    parser.add_argument("--network-archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=20261220, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    navigation = split_navigation(args.dataset_root, args.ue_root, args.output, args.seed)
    network, counts = split_network(args.network_archive, args.output, args.seed)
    pairs = pair_validation(navigation, network, args.output, args.seed)
    print(json.dumps(dict(navigation={k: v for k, v in navigation.items() if k != "episodes"},
                          network=counts, validation_pairs=pairs), indent=2))


if __name__ == "__main__":
    main()
