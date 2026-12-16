import copy
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

sys.path.append(str(Path(str(os.getcwd())).resolve()))

from assist import Assist
from env_uav import AirVLNENV
from src.common.param import args, data_args, model_args
from src.model_wrapper.profile_travel_llm import ProfileTravelModelWrapper
from src.vlnce_src.closeloop_util import CheckPort, finalize_eval_episode, initialize_env_eval, is_dist_avail_and_initialized, setup
from src.vlnce_src.collision_state import EpisodeCollisionState
from src.vlnce_src.comm_delay import BandwidthTrace, default_trace_path
from src.vlnce_src.continuous_runtime import evaluate
from src.vlnce_src.dino_monitor_online import DinoMonitor
from src.vlnce_src.eval_contract import check_collision_without_tiny_diff
from src.vlnce_src.fast_eval_time import FastEvalClock, configure_fast_eval_output
from utils.logger import logger


@dataclass
class Snapshot:
    request_id: int
    submitted_step: int
    episode: List[Dict[str, Any]]
    target_position: List[float]
    object_info: str
    assist_notice: Optional[str]
    observation_timestamp: int
    observation_pose: List[float]
    submitted_perf_time: float
    submitted_wall_time: float
    obs_latency_ms: float
    groundingdino_latency_ms: float
    submitted_logical_ms: Optional[float] = None
    planner_started_logical_ms: Optional[float] = None


@dataclass
class PlannerResult:
    request_id: int
    submitted_step: int
    observation_timestamp: int
    observation_pose: List[float]
    submitted_perf_time: float
    submitted_wall_time: float
    ready_wall_time: float
    obs_latency_ms: float
    groundingdino_latency_ms: float
    llm_latency_ms: float
    traj_latency_ms: float
    uplink_payload_bits: int
    uplink_payload_mb: float
    uplink_bandwidth_mbps: float
    uplink_latency_ms: float
    llm_output: List[List[float]]
    refined_waypoints: List[List[float]]
    submitted_logical_ms: Optional[float] = None
    edge_arrival_logical_ms: Optional[float] = None
    ready_logical_ms: Optional[float] = None
    # Coarse VLM goal that produced this result, kept so downstream correction
    # (TCM) can re-derive its virtual goal without another edge round-trip.
    # ``None`` on failures and on planners that do not profile the coarse stage.
    coarse_local: Optional[List[float]] = None
    coarse_goal_world: Optional[List[float]] = None


def _metric_summary(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def _write_jsonl_line(handle, payload):
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    handle.flush()


def _set_console_log_message_only():
    plain_formatter = logging.Formatter("%(message)s")
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setFormatter(plain_formatter)


def _point_delta(a, b):
    a_arr = np.asarray(a, dtype=np.float64).reshape(-1)[:3]
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)[:3]
    return float(np.linalg.norm(a_arr - b_arr))


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


def _active_action_delay_ms(active_result: Optional[PlannerResult], clock: Optional[FastEvalClock] = None):
    if active_result is None:
        return None
    if clock is not None:
        return clock.age_ms(active_result.submitted_logical_ms, active_result.submitted_perf_time)
    return float((time.perf_counter() - active_result.submitted_perf_time) * 1000.0)


def _active_state_drift_m(active_result: Optional[PlannerResult], current_pose):
    if active_result is None:
        return 0.0
    return float(math.dist(active_result.observation_pose, current_pose))


def _load_object_description():
    with open(args.object_name_json_path, "r") as handle:
        return {item["object_name"]: item["object_desc"] for item in json.load(handle)}


class ContinuousEpisodeState:
    """Per-episode state used by the DRL scheduler.

    ============
    TERMINATION  (DO NOT MODIFY without updating ALL paradigms)
    ============

    This file, ``continue_eval.py``, ``closeloop_util.py``, and
    ``drl_scheduler_env.py`` MUST share the same episode-level
    termination contract.  The three termination sources are:

    ┌─ Collision ─────────────────────────────────────────────┐
    │  Sim reports ``is_collisioned`` → dones=True             │
    └──────────────────────────────────────────────────────────┘

    ┌─ DINO (vision) ─────────────────────────────────────────┐
    │  DINO predicts done + NE ≤ 20 m  → success + dones (SR)  │
    │  DINO predicts done + NE > 20 m  → early_end flag ONLY   │
    │  (early_end does NOT terminate — lets episode continue   │
    │   so DINO can retry at closer range)                     │
    └──────────────────────────────────────────────────────────┘

    ┌─ NE trend (geometry) ───────────────────────────────────┐
    │  10 consecutive completed REQUESTs where NE did *not*    │
    │  decrease → dones=True  ("distance regression").         │
    │  Measured per REQUEST cycle, NOT per waypoint.          │
    └──────────────────────────────────────────────────────────┘

    ┌─ Safety caps ───────────────────────────────────────────┐
    │  control_step  ≥ maxWaypoints        → dones=True        │
    │  scheduler_step ≥ scheduler_max_steps → (DRL only)       │
    └──────────────────────────────────────────────────────────┘

    Post-hoc classification (episode-end, same across paradigms):
        success=True          → SR  (Success Rate)
        oracle_success=True   → OSR (Oracle – ever within 20 m)
        collision=True        → CR
        otherwise             → Failure

    ``oracle_success`` is a PASSIVE FLAG set by the sim whenever
    an actual control endpoint is within SUCCESS_DISTANCE of the target.  It
    NEVER triggers termination on its own.
    """

    def __init__(self, env_batch, eval_env: AirVLNENV, assist: Assist, ignore_tiny_diff: bool = False):
        self.eval_env = eval_env
        self.assist = assist
        self.ignore_tiny_diff = ignore_tiny_diff
        self.env_batch = env_batch
        self.target_position = env_batch["object_position"]
        self.traj = env_batch["trajectory"]
        self.ori_data_dir = env_batch["trajectory_dir"]
        self.object_info = _load_object_description().get(env_batch["object"]["asset_name"].replace("AA", ""))

        self.episode: List[Dict[str, Any]] = []
        self.dones = [False]
        self.collisions = [False]
        self.cr_state = EpisodeCollisionState()
        self.predict_dones = [False]
        self.success = False
        self.oracle_success = False
        self.early_end = False
        self.skip_saved = False
        self.distance_to_ends: List[float] = []
        self.request_ne_history: List[float] = []
        self.last_observation_timestamp: Optional[int] = None

        outputs = self.eval_env.reset()
        self.process_env_output(outputs)

    def _check_collision_for_continuous(self, observations, dones, collisions):
        if not self.ignore_tiny_diff:
            return self.assist.check_collision_by_depth([self.episode], observations, collisions, dones)
        return check_collision_without_tiny_diff([self.episode], observations, collisions, dones)

    def _append_unique_observations(self, observations: List[Dict[str, Any]]) -> None:
        for observation in observations:
            ts = observation["sensors"]["state"]["timestamp"]
            if self.last_observation_timestamp is not None and ts <= self.last_observation_timestamp:
                continue
            self.episode.append(observation)
            self.last_observation_timestamp = ts
            self.distance_to_ends.append(self._calculate_distance(observation))
        # keep 1024x1024 record frames only on newest episode entry
        # DinoMonitor/comm_delay/collision read only latest obs; older copies
        # of record frames are never written to disk - pure memory growth
        if len(self.episode) > 1:
            for e in self.episode[:-1]:
                if 'rgb_record' in e:
                    e.pop('rgb_record', None)
                    e.pop('depth_record', None)

    def _calculate_distance(self, observation: Dict[str, Any]) -> float:
        return float(
            np.linalg.norm(
                np.asarray(observation["sensors"]["state"]["position"], dtype=np.float64)
                - np.asarray(self.target_position, dtype=np.float64)
            )
        )

    def current_sim_pose(self) -> List[float]:
        return copy.deepcopy(self.eval_env.sim_states[0].pose[0:3])

    def sync_runtime_status_from_sim(self) -> None:
        sim_state = self.eval_env.sim_states[0]
        if self.cr_state.observe(sim_state.trajectory[-1:]):
            self.collisions[0] = True
            self.dones[0] = True
        if bool(getattr(sim_state, "is_end", False)):
            self.dones[0] = True
        if bool(getattr(sim_state, "oracle_success", False)):
            self.oracle_success = True
        self.distance_to_ends.append(self._calculate_distance_from_position(self.current_sim_pose()))
        # keep 1024x1024 record frames only on newest episode entry
        # DinoMonitor/comm_delay/collision read only latest obs; older copies
        # of record frames are never written to disk - pure memory growth
        if len(self.episode) > 1:
            for e in self.episode[:-1]:
                if 'rgb_record' in e:
                    e.pop('rgb_record', None)
                    e.pop('depth_record', None)

    REQUEST_REGRESSION_COUNT = 10

    def record_request_ne(self) -> None:
        """Record NE after a REQUEST completes and check regression.

        Distance regression is measured per **REQUEST cycle**, matching the
        original stop-and-go paradigm.  If NE has increased after each of the
        last ``REQUEST_REGRESSION_COUNT`` completed REQUESTs the drone is
        getting further from the target — mark as done.
        """
        current_ne = self._calculate_distance_from_position(self.current_sim_pose())
        self.request_ne_history.append(current_ne)
        if len(self.request_ne_history) < self.REQUEST_REGRESSION_COUNT:
            return
        recent = self.request_ne_history[-self.REQUEST_REGRESSION_COUNT:]
        if all(recent[i] <= recent[i + 1] for i in range(len(recent) - 1)):
            self.dones[0] = True

    def _calculate_distance_from_position(self, position) -> float:
        return float(
            np.linalg.norm(
                np.asarray(position, dtype=np.float64)
                - np.asarray(self.target_position, dtype=np.float64)
            )
        )

    def process_env_output(self, outputs) -> None:
        observations, dones, collisions, oracle_success = [list(x) for x in zip(*outputs)]
        collision_flags, done_flags = self._check_collision_for_continuous(observations, dones, collisions)
        self.dones = done_flags
        self.collisions = [self.cr_state.observe(observations[0])]
        if self.collisions[0]:
            self.dones[0] = True
        self.oracle_success = bool(oracle_success[0])
        self._append_unique_observations(observations[0])

    def build_snapshot(
        self,
        request_id: int,
        submitted_step: int,
        obs_latency_ms: float = 0.0,
        groundingdino_latency_ms: float = 0.0,
    ) -> Snapshot:
        latest = self.episode[-1]
        return Snapshot(
            request_id=request_id,
            submitted_step=submitted_step,
            episode=copy.deepcopy(self.episode),
            target_position=copy.deepcopy(self.target_position),
            object_info=self.object_info,
            assist_notice=self.assist.get_assist_notice(
                [self.episode],
                [self.traj],
                [self.object_info],
                [self.target_position],
            )[0],
            observation_timestamp=int(latest["sensors"]["state"]["timestamp"]),
            observation_pose=copy.deepcopy(latest["sensors"]["state"]["position"][0:3]),
            submitted_perf_time=time.perf_counter(),
            submitted_wall_time=time.time(),
            obs_latency_ms=float(obs_latency_ms),
            groundingdino_latency_ms=float(groundingdino_latency_ms),
        )

    def run_dino_and_update_metric(self, model_wrapper: ProfileTravelModelWrapper) -> float:
        dino_start = time.perf_counter()
        self.predict_dones = model_wrapper.predict_done([self.episode], [self.object_info])
        dino_latency_ms = (time.perf_counter() - dino_start) * 1000.0
        if not self.dones[0] and self.predict_dones[0]:
            current_distance = self.distance_to_ends[-1]
            if current_distance <= 20:
                self.success = True
                self.dones[0] = True
            elif current_distance > 20:
                self.early_end = True
        return dino_latency_ms

    def maybe_finalize(self, force=False) -> bool:
        self.skip_saved = finalize_eval_episode(
            self.episode, self.ori_data_dir, self.success, self.oracle_success,
            self.dones[0], self.skip_saved, force,
        )
        return self.skip_saved


class RuleBasedScheduler:
    """Choose request events and movement independently."""

    def decide(self, buffer_remaining, space_shift_m, consumed_waypoint):
        request_reason = None
        if buffer_remaining == 0:
            request_reason = "buffer_empty"
        elif buffer_remaining == 3 and consumed_waypoint:
            request_reason = "buffer_low"

        move = buffer_remaining > 0 and space_shift_m < 3.0
        return request_reason, move


def eval(model_wrapper, assist, eval_env, eval_save_dir, profile_log_path, summary_path,
         bandwidth_trace, enable_comm_delay, chunk_waypoints):
    return evaluate(
        model_wrapper, assist, eval_env, eval_save_dir, profile_log_path, summary_path,
        bandwidth_trace, enable_comm_delay, chunk_waypoints, mode="rule",
        rule_scheduler=RuleBasedScheduler(),
    )


if __name__ == "__main__":
    _set_console_log_message_only()
    configure_fast_eval_output(args, "rule_based")
    eval_save_path = args.eval_save_path
    eval_json_path = args.eval_json_path
    dataset_path = args.dataset_path

    if not os.path.exists(eval_save_path):
        os.makedirs(eval_save_path)
    profile_log_dir = os.path.join(eval_save_path, "profile_logs")
    os.makedirs(profile_log_dir, exist_ok=True)

    enable_comm_delay = _as_bool(args.enable_comm_delay)
    trace_path = Path(args.comm_trace_csv_path) if args.comm_trace_csv_path else Path(default_trace_path())
    if not trace_path.exists():
        raise FileNotFoundError(f"bandwidth trace not found: {trace_path}")
    chunk_waypoints = max(1, int(args.chunk_waypoints))
    bandwidth_trace = BandwidthTrace(trace_path, cycle=True)
    logger.info(
        f"Loaded bandwidth trace: {trace_path} ({bandwidth_trace.sample_count} samples), "
        f"enable_comm_delay={enable_comm_delay}, scheduler=rule"
    )

    setup()

    assert CheckPort(), "error port"

    eval_env = initialize_env_eval(dataset_path=dataset_path, save_path=eval_save_path, eval_json_path=eval_json_path)

    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()

    args.DistributedDataParallel = False

    model_wrapper = ProfileTravelModelWrapper(model_args=model_args, data_args=data_args)
    model_wrapper.dino_moinitor = DinoMonitor.get_instance()

    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)

    print("Assist setting: always_help --", args.always_help, "    use_gt --", args.use_gt)

    profile_log_path = os.path.join(profile_log_dir, f"rule_based_{args.make_dir_time}.jsonl")
    summary_path = os.path.join(profile_log_dir, f"rule_based_{args.make_dir_time}_summary.json")

    eval(
        model_wrapper=model_wrapper,
        assist=assist,
        eval_env=eval_env,
        eval_save_dir=eval_save_path,
        profile_log_path=profile_log_path,
        summary_path=summary_path,
        bandwidth_trace=bandwidth_trace,
        enable_comm_delay=enable_comm_delay,
        chunk_waypoints=chunk_waypoints,
    )

    eval_env.delete_VectorEnvUtil()
