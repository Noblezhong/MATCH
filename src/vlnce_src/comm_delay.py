import csv
import hashlib
from pathlib import Path

import numpy as np


def default_trace_path() -> Path:
    return Path(__file__).resolve().parents[2] / "bandwidth" / "ucc4g_bandwidth_trace.csv"


class BandwidthTrace:
    def __init__(self, csv_path, cycle=True):
        self.csv_path = Path(csv_path)
        self.cycle = bool(cycle)
        self.samples_bps = self._load_samples(self.csv_path)
        if not self.samples_bps:
            raise ValueError(f"No bandwidth samples found in {self.csv_path}")
        self.sample_count = len(self.samples_bps)
        self._index = 0

    def _load_samples(self, csv_path):
        samples = []
        with open(csv_path, "r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                value = None
                for key in ("bandwidth_mbps", "Bandwidth_Mbps", "mbps", "Mbps"):
                    if key in row and row[key] not in (None, ""):
                        value = float(row[key]) * 1e6
                        break
                if value is None:
                    for cell in row.values():
                        if cell not in (None, ""):
                            value = float(cell) * 1e6
                            break
                # Keep zero-throughput samples: they encode measured link
                # outages.  All-positive traces are unaffected.
                if value is not None and value >= 0:
                    samples.append(value)
        return samples

    def next_bandwidth_bps(self):
        value = self.samples_bps[self._index]
        if self._index + 1 < self.sample_count:
            self._index += 1
        elif self.cycle:
            self._index = 0
        return value


    def reset(self, index=0):
        self._index = int(index) % self.sample_count

    def bandwidth_at_ms(self, elapsed_ms: float) -> float:
        """Time-anchored sample: offset from the current _index (episode hash
        start set by reset_for_episode) by logical elapsed ms, 1 sample per
        second, cycled over the trace. Purely a function of elapsed time --
        decoupled from request count so all paradigms see the same bandwidth
        at the same logical time in the same episode."""
        idx = (self._index + int(max(0.0, elapsed_ms) // 1000.0)) % self.sample_count
        return self.samples_bps[idx]

    def reset_for_episode(self, seq_name):
        digest = hashlib.sha256(str(seq_name).encode("utf-8")).hexdigest()
        self.reset(int(digest[:8], 16))

    def outage_resume_ms(self, elapsed_ms: float) -> tuple:
        """(resume_ms, resume_bps) for a request sampled at ``elapsed_ms``.

        Positive sampled bandwidth: (0.0, that bandwidth).  Zero-bandwidth
        sample (measured link outage): the upload pauses and completes at the
        first positive second at or after the sampled second -- returns the
        offset to that second in ms and its bandwidth.  Purely a function of
        the trace and elapsed logical time (no index advance, thread-safe).
        """
        base = int(max(0.0, float(elapsed_ms)) // 1000.0)
        idx0 = (self._index + base) % self.sample_count
        if self.samples_bps[idx0] > 0:
            return 0.0, self.samples_bps[idx0]
        for offset in range(self.sample_count):
            probe = (idx0 + offset) % self.sample_count
            if self.samples_bps[probe] > 0:
                return float(offset * 1000), self.samples_bps[probe]
        # trace has no positive sample at all: delivery never completes
        return float("inf"), self.samples_bps[idx0]


def calculate_latency_ms(payload_bits, bandwidth_bps):
    """Uplink latency in ms; non-positive bandwidth (link outage) is unbounded."""
    if bandwidth_bps <= 0:
        # 零带宽（断网）：上行不可完成，返回 inf。预测侧（predicted_remaining_ms）
        # 用它触发 NCN 接管；实际送达时延由 _run_job 的 deferred-delivery 分支给出。
        return float("inf")
    return float(payload_bits) / float(bandwidth_bps) * 1000.0


def estimate_uplink_payload_bits_from_outputs(outputs):
    payload_bytes = 0
    observations = []
    for item in outputs:
        if isinstance(item, (list, tuple)) and len(item) > 0:
            env_obs = item[0]
        else:
            env_obs = item
        if isinstance(env_obs, (list, tuple)) and len(env_obs) > 0:
            observations.append(env_obs)

    for env_obs in observations:
        latest = env_obs[-1]
        for key in ("rgb", "depth", "rgb_record", "depth_record"):
            if key not in latest:
                continue
            for item in latest[key]:
                payload_bytes += int(np.asarray(item).nbytes)
    payload_bits = payload_bytes * 8
    payload_mb = payload_bytes / (1024.0 * 1024.0)
    return payload_bytes, payload_bits, payload_mb


def estimate_uplink_payload_bits_from_episodes(episodes):
    payload_bytes = 0
    for episode in episodes:
        if not episode:
            continue
        latest = episode[-1]
        for key in ("rgb", "depth", "rgb_record", "depth_record"):
            if key not in latest:
                continue
            for item in latest[key]:
                payload_bytes += int(np.asarray(item).nbytes)
    payload_bits = payload_bytes * 8
    payload_mb = payload_bytes / (1024.0 * 1024.0)
    return payload_bytes, payload_bits, payload_mb


class EpisodeBandwidthTrace:
    """Replay one fixed validation recording and offset for each navigation task."""

    def __init__(self, pairs_path, trace_root):
        import json

        root = Path(trace_root).resolve()
        self.pairs = {}
        self.traces = {}
        for row in json.loads(Path(pairs_path).read_text()):
            key = row["uuid"]
            name = row["trace_file"]
            path = (root / name).resolve()
            if not key or key in self.pairs or not path.is_relative_to(root):
                raise ValueError(f"Invalid episode or trace for {key}")
            if name not in self.traces:
                self.traces[name] = BandwidthTrace(path, cycle=True)
            offset = row["start_second"]
            if type(offset) is not int or not 0 <= offset < self.traces[name].sample_count:
                raise ValueError(f"Invalid starting second for {key}")
            self.pairs[key] = (name, offset)
        if not self.pairs:
            raise ValueError("Empty episode network manifest")

    def reset_for_episode(self, seq_name):
        self.active_file, self.active_start = self.pairs[seq_name]
        self.active = self.traces[self.active_file]
        self.active.reset(self.active_start)

    def bandwidth_at_ms(self, elapsed_ms):
        return self.active.bandwidth_at_ms(elapsed_ms)

    def outage_resume_ms(self, elapsed_ms):
        return self.active.outage_resume_ms(elapsed_ms)
