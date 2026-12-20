"""Per-episode AHS, TCM and NCN behavior for the shared evaluator."""
import time

import numpy as np

from src.common.param import args
from src.vlnce_src.aerodpo_eval_contract import resolve_aerodpo_stop
from src.vlnce_src.closeloop_util import target_distance_increasing_for_10frames
from src.vlnce_src.trajcorr_apply import TcmRuntime
from src.vlnce_src.terminal_service import TerminalClient, ahs_action_mask

NCN_BANDWIDTH_BPS = 25_000_000.0
AHS_ACTIONS = ("STOP_REQUEST", "STOP_NO_REQUEST", "CONTINUE_REQUEST", "CONTINUE_NO_REQUEST")


class MatchEpisode:
    def __init__(self, scheduler, ncn, state, clock, planner, write):
        self.scheduler = scheduler
        self.ncn = ncn
        self.state = state
        self.clock = clock
        self.planner = planner
        self.write = write
        self.tcm = TcmRuntime(args.trajcorr_mode == "on", args.trajcorr_state_shift_threshold_m)
        self.initialized = False
        self.ncn_active = False
        self.idle_retry = False
        self.decisions = 0
        self.ncn_actions = 0
        self.ncn_takeovers = 0
        self.ncn_recoveries = 0
        self.ncn_ne = []
        self.ncn_interval_actions = 0
        self.ncn_early_end = False
        self.terminal_reason = None

    def policy_inputs(self, remaining, active):
        now = self.clock.now_ms
        bandwidth = self.planner.trace.bandwidth_at_ms(now)
        inflight = self.planner.has_applicable_inflight()
        drift = (np.linalg.norm(np.asarray(active.observation_pose) - self.state.current_sim_pose())
                 if active else 0.0)
        # Estimate using only the submitted uplink cost and previously applied
        # inference times. Fast Eval can internally know future events.
        estimated_service_ms = getattr(self, "estimated_service_ms", 500.0)
        if active is not None and active.request_id != getattr(self, "last_latency_id", None):
            observed = float(getattr(active, "edge_service_ms", estimated_service_ms))
            estimated_service_ms = 0.8 * estimated_service_ms + 0.2 * observed
            self.estimated_service_ms = estimated_service_ms
            self.last_latency_id = active.request_id
        with self.planner._changed:
            pending = [j for j in self.planner.jobs
                       if j.snapshot.request_id > self.planner._latest_applied_id]
            estimated = min((max(0.0, j.arrival + estimated_service_ms - now)
                             for j in pending), default=0.0)
        observation = np.clip(np.array([
            remaining / 7.0, bandwidth / 1e8, float(inflight),
            drift / float(args.scheduler_drift_norm_m or 2.5), estimated / 5000.0,
        ], dtype=np.float32), 0, 10)
        mask = ahs_action_mask(remaining, inflight)
        return observation, mask

    def decide(self, remaining, active, selected=None):
        observation, mask = self.policy_inputs(remaining, active)
        inflight = bool(observation[2])
        if selected is None:
            prediction_start = time.perf_counter()
            selected, _ = self.scheduler.predict(observation, deterministic=True, action_masks=mask)
            if isinstance(self.scheduler, TerminalClient):
                self.clock.advance_blocking(self.scheduler.last_policy_ms)
                self.clock.exclude_wall_time(self.scheduler.last_policy_transport_ms)
            else:
                self.clock.advance_blocking((time.perf_counter() - prediction_start) * 1000.0)
        action = int(selected)
        if not mask[action]:
            raise ValueError(f"Illegal masked AHS action {action} for {mask}")
        idle = action == 1 and not inflight
        if idle and self.idle_retry:
            action = 0
            idle = False
        self.idle_retry = idle
        self.decisions += 1
        self.write(dict(record_type="scheduler", scheduler_action=AHS_ACTIONS[action],
                        ppo_action=AHS_ACTIONS[int(selected)], buffer_remaining=remaining,
                        control_step=self.planner.control_step(), inflight=inflight,
                        scheduler_observation=observation.tolist(), scheduler_action_mask=mask,
                        **self.clock.metadata()))
        return action in (0, 2), action >= 2

    def enter_ncn(self):
        self.planner.retire_requests("ncn")
        self.ncn_active = True
        self.ncn_ne = [self.state._calculate_distance_from_position(self.state.current_sim_pose())]
        self.ncn_interval_actions = 0
        self.ncn_early_end = False
        self.ncn_takeovers += 1
        self.idle_retry = False
        self.write(dict(record_type="ncn_takeover", control_step=self.planner.control_step(),
                        **self.clock.metadata()))

    def recover(self):
        self.ncn_active = False
        self.ncn_recoveries += 1
        self.ncn_ne = []
        self.write(dict(record_type="ncn_recovered", control_step=self.planner.control_step(),
                        **self.clock.metadata()))

    def correct(self, result, return_pose):
        self.idle_retry = False
        effective, fields = self.tcm.apply_result(
            self.state, self.state.eval_env, self.planner.model_wrapper, self.clock,
            result, return_pose=return_pose,
            on_takeover=lambda: self.planner.retire_requests("tcm"),
        )
        if effective is not result and not self.tcm.lock_active:
            self.tcm.target_lock.resume_normal()
        return effective, fields

    def after_tcm_step(self, remaining):
        lock = self.tcm.target_lock
        pose = np.asarray(self.state.current_sim_pose())
        reason = lock.evaluate(pose)
        if reason is None and not remaining:
            reason = lock.mark_buffer_exhausted()
        if reason is None:
            return remaining
        if lock.direction_world is not None:
            remaining = [point for point in remaining
                         if np.dot(np.asarray(point) - pose, lock.direction_world) > 0]
        self.tcm.stats.lock_completions[reason] += 1
        lock.resume_normal()
        self.write(dict(record_type="tcm_unlock", reason=reason, buffer_remaining=len(remaining),
                        control_step=self.planner.control_step(), **self.clock.metadata()))
        return remaining

    def ncn_action(self):
        if self.ncn_interval_actions >= int(args.ncn_max_consecutive_actions):
            self.terminal_reason = "ncn_action_limit"
            self.state.dones[0] = True
            return None, {}
        start = time.perf_counter()
        obs = self.state.eval_env.get_aerodpo_rgb_observations()[0]
        capture_ms = (time.perf_counter() - start) * 1000.0
        self.clock.advance_blocking(capture_ms)
        response, roundtrip_ms = self.ncn.act(
            obs, self.state.target_position, self.state.env_batch["instruction"],
        )
        service_ms = float(response["service_ms"])
        transport_ms = max(0.0, roundtrip_ms - service_ms)
        self.clock.exclude_wall_time(transport_ms)
        self.clock.advance_blocking(service_ms)
        return response["action"], dict(ncn_stop=response["stop"], ncn_obs_ms=capture_ms,
                                        ncn_service_ms=service_ms, ncn_transport_ms=transport_ms)

    def evaluate_ncn_step(self, model_stop):
        self.ncn_actions += 1
        self.ncn_interval_actions += 1
        self.state.oracle_success = bool(self.state.eval_env.sim_states[0].oracle_success)
        ne = self.state._calculate_distance_from_position(self.state.current_sim_pose())
        self.ncn_ne.append(ne)
        if self.state.dones[0]:
            return
        if target_distance_increasing_for_10frames(self.ncn_ne):
            self.state.dones[0] = True
            self.terminal_reason = "ncn_ne_trend"
            return
        outcome = resolve_aerodpo_stop(model_stop, ne)
        if outcome == "early_end":
            self.ncn_early_end = True
        if model_stop and self.ncn_early_end and self.state.oracle_success:
            self.state.dones[0] = True
            self.terminal_reason = "ncn_early_end"
        elif outcome == "success" and not self.ncn_early_end:
            self.state.success = True
            self.state.dones[0] = True
            self.terminal_reason = "success"

    def metrics(self):
        return dict(ncn_actions=self.ncn_actions, ncn_takeovers=self.ncn_takeovers,
                    ncn_recoveries=self.ncn_recoveries, scheduler_decisions=self.decisions,
                    terminal_reason=self.terminal_reason, **self.tcm.stats.as_dict())
