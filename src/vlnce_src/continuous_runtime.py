"""Logical-arrival ordered edge execution; scheduling policy belongs to callers."""
import uuid
import copy, json, math, time
from bisect import bisect_left
from threading import Condition, Lock, Thread
from types import SimpleNamespace as NS
import numpy as np
import torch
from src.common.param import args
from src.vlnce_src.comm_delay import calculate_latency_ms, estimate_uplink_payload_bits_from_episodes
from src.vlnce_src.fast_eval_time import FastEvalClock, action_timing
from src.vlnce_src.closeloop_util import target_distance_increasing_for_10frames

def request_due(step, interval):
    return step > 0 and step % max(1, int(interval)) == 0

def capture(state, clock):
    """Capture with the existing depth check, including the five-step evaluator."""
    return _capture(state, clock, state.process_env_output)

def capture_observation(state, clock):
    """Capture for asynchronous requests; evaluation runs separately every five steps."""
    return _capture(state, clock, state.record_env_output)

def _capture(state, clock, process_output):
    start = time.perf_counter()
    outputs = state.eval_env.get_obs()
    captured_at = time.perf_counter()
    state._last_capture_logical_ms = (
        clock.now_ms + (captured_at - start) * 1000.0 if clock.enabled
        else clock.logical_at_perf(captured_at)
    )
    process_output(outputs)
    state._last_capture_step = int(state.eval_env.sim_states[0].step)
    ms = (time.perf_counter() - start) * 1000
    clock.advance_blocking(ms)
    return ms

def check_evaluation(state, model, clock, step, write=lambda r: None, *, account_ne=False):
    if step == 0 or step % 5 or step == getattr(state, '_evaluation_checked_step', 0):
        return None
    state._evaluation_checked_step = step
    obs = capture(state, clock)
    ne_start = time.perf_counter() if account_ne else None
    ne = state._calculate_distance_from_position(state.current_sim_pose())
    state.request_ne_history.append(ne)
    if target_distance_increasing_for_10frames(state.request_ne_history):
        state.dones[0] = True
    ne_ms = (time.perf_counter() - ne_start) * 1000.0 if account_ne else 0.0
    if account_ne:
        clock.advance_blocking(ne_ms)
    dino = 0.0
    if not state.dones[0]:
        dino = state.run_dino_and_update_metric(model)
        clock.advance_blocking(dino)
    evaluation_fields = {'ne_check_latency_ms': ne_ms} if account_ne else {}
    write(dict(record_type='evaluation_check', control_step=step, ne_m=ne, obs_latency_ms=obs, groundingdino_latency_ms=dino, **evaluation_fields, **clock.metadata()))
    return obs

def run_decision_cycle(state, eval_env, model, planner, counter, step, clock, reason='periodic'):
    obs = capture(state, clock)
    if not state.dones[0]:
        snap = state.build_snapshot(counter + 1, step, obs, 0.0)
        planner.submit(snap, reason)
        counter = snap.request_id
    return (counter, None, obs, 0.0, False)

class AsyncEdgePlanner:

    def __init__(self, model_wrapper, bandwidth_trace, enable_comm_delay, clock):
        self.model_wrapper = model_wrapper
        self.trace = bandwidth_trace
        self.enable = enable_comm_delay
        self.clock = clock
        # TODO: revisit the 30 s retry fallback after baseline evaluation.
        # Only live edge requests may retry. On TCM/NCN takeover retire old
        # jobs before retry_expired() or wait_result() can resubmit them.
        self.timeout_ms = float(args.continuous_request_timeout_ms)
        self.jobs = []
        self.next_id = 0
        self.compute_end = 0.0
        self.state = None
        self.capture_observation = capture
        self.record_event = lambda r: None

    def bind_state(self, state, record_event):
        self.state = state
        self.record_event = record_event

    def submit(self, snapshot, reason='periodic', *, bandwidth=None, submitted_ms=None):
        start = self.clock.now_ms if submitted_ms is None else submitted_ms
        _, bits, mb = estimate_uplink_payload_bits_from_episodes([snapshot.episode])
        bw = self.trace.bandwidth_at_ms(start) if bandwidth is None else bandwidth
        uplink = calculate_latency_ms(bits, bw) if self.enable else 0.0
        # MATCH must send the initial request to the edge even through an outage.
        # The upload starts when the trace next has capacity.
        if reason == 'match_initial' and self.enable and bw == 0:
            resume, resume_bps = self.trace.outage_resume_ms(start)
            if not math.isfinite(resume):
                raise RuntimeError('MATCH initial edge request cannot use an all-zero trace')
            uplink = resume + calculate_latency_ms(bits, resume_bps)
        if not hasattr(snapshot, 'observation_logical_ms'):
            snapshot.observation_logical_ms = getattr(self.state, '_last_capture_logical_ms', start)
        snapshot.request_id = self.next_id
        self.next_id += 1
        snapshot.submitted_logical_ms = start
        snapshot.planner_started_logical_ms = start
        deadline = start + self.timeout_ms
        if reason == 'match_initial' and math.isfinite(uplink):
            deadline = max(deadline, start + uplink + self.timeout_ms)
        self.jobs.append(NS(snapshot=snapshot, start=start, arrival=start + uplink, deadline=deadline, bits=bits, mb=mb, bw=bw, uplink=uplink, result=None, started=False))
        self.record_event(dict(record_type='request', request_id=snapshot.request_id, request_reason=reason, submitted_after_exec_step=snapshot.submitted_step, observation_logical_ms=snapshot.observation_logical_ms, observation_pose=snapshot.observation_pose, uplink_start_logical_ms=start, edge_arrival_logical_ms=start + uplink, obs_latency_ms=snapshot.obs_latency_ms, uplink_latency_ms=uplink, uplink_bandwidth_mbps=bw / 1000000.0, **self.clock.metadata()))
        return True

    def has_inflight(self):
        return bool(self.jobs)

    def has_pending_or_running(self):
        return bool(self.jobs)

    def predicted_remaining_ms(self, estimated_compute_ms):
        if not self.jobs:
            return None
        return max(0, min((j.result.ready_logical_ms if j.result else max(j.arrival, self.compute_end) + estimated_compute_ms for j in self.jobs)) - self.clock.now_ms)

    def _pump(self):
        while True:
            pending = [j for j in self.jobs if not j.started and math.isfinite(j.arrival) and (j.arrival <= j.deadline)]
            if not pending:
                return
            j = min(pending, key=lambda j: (j.arrival, j.snapshot.request_id))
            begin = max(j.arrival, self.compute_end)
            if begin > self.clock.now_ms or begin > j.deadline:
                return
            j.started = True
            s = j.snapshot
            inputs, rot = self.model_wrapper.prepare_inputs([s.episode], [s.target_position], [s.assist_notice])
            with torch.inference_mode():
                refined, p = self.model_wrapper.run_profiled(inputs=inputs, episodes=[s.episode], rot_to_targets=rot)
            ready = begin + p['llm_latency_ms'] + p['traj_latency_ms']
            self.compute_end = ready
            j.result = NS(**vars(s), ready_wall_time=time.time(), llm_latency_ms=p['llm_latency_ms'], traj_latency_ms=p['traj_latency_ms'], uplink_payload_bits=j.bits, uplink_payload_mb=j.mb, uplink_bandwidth_mbps=j.bw / 1000000.0, uplink_latency_ms=j.uplink, llm_output=copy.deepcopy(p['llm_output']), coarse_local=copy.deepcopy(p['coarse_local'][0]), coarse_goal_world=copy.deepcopy(p['coarse_goal_world'][0]), refined_waypoints=np.asarray(refined[0]).tolist(), edge_arrival_logical_ms=j.arrival, ready_logical_ms=ready)
            self.record_event(dict(record_type='edge_compute', request_id=s.request_id, edge_arrival_logical_ms=j.arrival, compute_start_logical_ms=begin, result_ready_logical_ms=ready, **self.clock.metadata()))

    def poll_result(self):
        self._pump()
        ready = [j for j in self.jobs if j.result and j.result.ready_logical_ms <= min(self.clock.now_ms, j.deadline)]
        if not ready:
            return None
        j = min(ready, key=lambda j: (j.result.ready_logical_ms, j.snapshot.request_id))
        self.jobs.remove(j)
        return j.result

    def advance(self, ms):
        target = self.clock.now_ms + ms
        if self.clock.enabled:
            self.clock.advance_to(target)
        else:
            time.sleep(max(0, ms) / 1000)
        self._pump()

    def retry_expired(self):
        expired = [j for j in self.jobs if j.deadline <= self.clock.now_ms and (j.result is None or j.result.ready_logical_ms > j.deadline)]
        for j in expired:
            self.jobs.remove(j)
            self.record_event(dict(record_type='request_timeout', request_id=j.snapshot.request_id, submitted_after_exec_step=self.control_step(), **self.clock.metadata()))
            obs = self.capture_observation(self.state, self.clock)
            if not self.state.dones[0]:
                self.submit(self.state.build_snapshot(self.next_id, self.control_step(), obs, 0.0), 'timeout_retry')
        return bool(expired)

    def wait_result(self):
        while self.jobs:
            r = self.poll_result()
            if r:
                return r
            expired = self.retry_expired()
            if self.state and self.state.dones[0]:
                return None
            if expired:
                continue
            events = [j.deadline for j in self.jobs]
            for j in self.jobs:
                events.append(j.result.ready_logical_ms if j.result else max(j.arrival, self.compute_end))
            target = min((t for t in events if t > self.clock.now_ms))
            self.advance(target - self.clock.now_ms)
        raise RuntimeError('No request to wait for')

    def close(self):
        self.jobs.clear()
FixedStepEdgePlanner = AsyncEdgePlanner


class NavigationEdgePlanner(AsyncEdgePlanner):
    """One edge server for the asynchronous paradigms, with two clock modes."""

    def __init__(self, model_wrapper, bandwidth_trace, enable_comm_delay, clock):
        super().__init__(model_wrapper, bandwidth_trace, enable_comm_delay, clock)
        self.capture_observation = capture_observation
        self._changed = Condition()
        self._closed = False
        self._error = None
        self._latest_applied_id = -1
        self.retry_request = None
        self._worker = None
        if not clock.enabled:
            self._worker = Thread(target=self._run_wall_worker, daemon=True)
            self._worker.start()

    def submit(self, snapshot, reason='periodic', *, bandwidth=None, submitted_ms=None):
        with self._changed:
            result = super().submit(snapshot, reason, bandwidth=bandwidth, submitted_ms=submitted_ms)
            self._changed.notify_all()
            return result

    def _next_job(self, edge_free_ms):
        eligible = [
            job for job in self.jobs
            if not job.started and math.isfinite(job.arrival)
            and max(job.arrival, edge_free_ms) <= job.deadline
        ]
        return min(eligible, key=lambda job: (job.arrival, job.snapshot.request_id), default=None)

    def _process_job(self, job, begin):
        snapshot = job.snapshot
        start = time.perf_counter()
        with torch.inference_mode():
            inputs, rotations = self.model_wrapper.prepare_inputs(
                [snapshot.episode], [snapshot.target_position], [snapshot.assist_notice],
            )
            waypoints, profile = self.model_wrapper.run_profiled(
                inputs=inputs, episodes=[snapshot.episode], rot_to_targets=rotations,
            )
            refined_waypoints = np.asarray(waypoints[0]).tolist()
        transport_ms = float(profile.get("transport_ms", 0.0))
        service_ms = max(0.0, (time.perf_counter() - start) * 1000.0 - transport_ms)
        ready = begin + service_ms if self.clock.enabled else max(begin, self.clock.now_ms - transport_ms)
        coarse_ready = ready - profile["traj_latency_ms"] if "transport_ms" in profile else ready
        return NS(
            **vars(snapshot),
            ready_wall_time=time.time(),
            llm_latency_ms=profile['llm_latency_ms'],
            traj_latency_ms=profile['traj_latency_ms'],
            edge_service_ms=service_ms,
            terminal_transport_ms=transport_ms,
            uplink_payload_bits=job.bits,
            uplink_payload_mb=job.mb,
            uplink_bandwidth_mbps=job.bw / 1000000.0,
            uplink_latency_ms=job.uplink,
            refined_waypoints=refined_waypoints,
            coarse_local=copy.deepcopy(profile.get('coarse_local', [None])[0]),
            coarse_goal_world=copy.deepcopy(profile.get('coarse_goal_world', [None])[0]),
            edge_arrival_logical_ms=job.arrival,
            ready_logical_ms=ready,
            coarse_ready_logical_ms=coarse_ready,
        )

    def _publish(self, job, begin, result):
        self.compute_end = result.ready_logical_ms
        job.result = result
        self.record_event(dict(
            record_type='edge_compute',
            request_id=job.snapshot.request_id,
            edge_arrival_logical_ms=job.arrival,
            compute_start_logical_ms=begin,
            edge_service_ms=result.edge_service_ms,
            terminal_transport_ms=result.terminal_transport_ms,
            llm_latency_ms=result.llm_latency_ms,
            traj_latency_ms=result.traj_latency_ms,
            result_ready_logical_ms=result.ready_logical_ms,
            coarse_ready_logical_ms=result.coarse_ready_logical_ms,
            **self.clock.metadata(),
        ))

    def _pump(self):
        if not self.clock.enabled:
            return
        while True:
            job = self._next_job(self.compute_end)
            if job is None:
                return
            begin = max(job.arrival, self.compute_end)
            if begin > self.clock.now_ms:
                return
            job.started = True
            self._publish(job, begin, self._process_job(job, begin))

    def _run_wall_worker(self):
        try:
            while True:
                with self._changed:
                    while not self._closed:
                        now = self.clock.now_ms
                        job = self._next_job(now)
                        if job is None:
                            self._changed.wait()
                        elif job.arrival > now:
                            self._changed.wait((job.arrival - now) / 1000.0)
                        else:
                            job.started = True
                            break
                    else:
                        return
                result = self._process_job(job, now)
                with self._changed:
                    if self._closed:
                        return
                    self._publish(job, now, result)
                    self._changed.notify_all()
        except Exception as error:
            with self._changed:
                self._error = error
                self._changed.notify_all()

    def _take_ready(self):
        if self._error is not None:
            raise self._error
        now = self.clock.now_ms
        ready = [
            job for job in self.jobs if job.result is not None
            and job.result.ready_logical_ms <= min(now, job.deadline)
        ]
        if not ready:
            return None
        newest = max(ready, key=lambda job: job.snapshot.request_id)
        use_newest = newest.snapshot.request_id > self._latest_applied_id
        for job in ready:
            self.jobs.remove(job)
            if job is not newest or not use_newest:
                self.record_event(dict(
                    record_type='stale_result',
                    request_id=job.snapshot.request_id,
                    **self.clock.metadata(),
                ))
        if use_newest:
            self._latest_applied_id = newest.snapshot.request_id
            return newest.result
        return None

    def poll_result(self):
        self._pump()
        with self._changed:
            return self._take_ready()

    def poll_coarse_for_correction(self, should_correct):
        """A split result can trigger TCM before its normal waypoints are ready.

        In accelerated execution both inference durations are measured before
        simulating their completion times. Only eligible, newer guidance may
        trigger this event. Normal guidance remains gated on trajectory readiness.
        """
        if not self.clock.enabled or should_correct is None:
            return None
        self._pump()
        with self._changed:
            now = self.clock.now_ms
            candidates = [job for job in self.jobs if job.result is not None
                          and job.snapshot.request_id > self._latest_applied_id
                          and getattr(job.result, "coarse_ready_logical_ms", now + 1) <= min(now, job.deadline)
                          and now < job.result.ready_logical_ms]
            if not candidates:
                return None
            job = max(candidates, key=lambda item: item.snapshot.request_id)
            if not should_correct(job.result):
                return None
            self.jobs.remove(job)
            self._latest_applied_id = job.snapshot.request_id
            return job.result

    def has_applicable_inflight(self):
        with self._changed:
            return any(job.snapshot.request_id > self._latest_applied_id for job in self.jobs)

    def retire_requests(self, reason):
        self._pump()
        with self._changed:
            for job in self.jobs:
                self.record_event(dict(record_type='retired_request', reason=reason,
                                       request_id=job.snapshot.request_id, **self.clock.metadata()))
            self.jobs.clear()
            self._changed.notify_all()

    def retry_expired(self, *, replacement_submitted=False, retry=True):
        with self._changed:
            now = self.clock.now_ms
            expired = [
                job for job in self.jobs if job.deadline <= now
                and (job.result is None or job.result.ready_logical_ms > job.deadline)
            ]
            for job in expired:
                self.jobs.remove(job)
        for job in expired:
            self.record_event(dict(
                record_type='request_timeout', request_id=job.snapshot.request_id,
                submitted_after_exec_step=self.control_step(), **self.clock.metadata(),
            ))
            if not retry or replacement_submitted or job.snapshot.request_id <= self._latest_applied_id:
                continue
            if self.retry_request is not None:
                self.retry_request()
                # A single fresh observation replaces expired requests. The hook
                # may instead hand control to NCN and invalidate the entire queue.
                retry = False
                continue
            obs = self.capture_observation(self.state, self.clock)
            if self.state.dones[0]:
                break
            self.submit(self.state.build_snapshot(self.next_id, self.control_step(), obs, 0.0), 'timeout_retry')
        return bool(expired)

    def wait_result(self, *, retry=True, coarse_predicate=None):
        while True:
            result = self.poll_result()
            if result is None:
                result = self.poll_coarse_for_correction(coarse_predicate)
            if result is not None:
                return result
            if self.retry_expired(retry=retry):
                if self.state.dones[0]:
                    return None
                continue
            with self._changed:
                applicable = [job for job in self.jobs
                              if job.snapshot.request_id > self._latest_applied_id]
                if not applicable:
                    return None
                now = self.clock.now_ms
                if not self.clock.enabled:
                    result = self._take_ready()
                    if result is not None:
                        return result
                    deadline = min(job.deadline for job in applicable)
                    if deadline > now:
                        self._changed.wait((deadline - now) / 1000.0)
                    continue
                events = [job.deadline for job in applicable]
                # Earlier requests can still use the edge, even if they can
                # no longer update the UAV.
                for job in self.jobs:
                    if job.result is not None:
                        events.append(job.result.ready_logical_ms)
                        if coarse_predicate is not None:
                            events.append(getattr(job.result, "coarse_ready_logical_ms", job.result.ready_logical_ms))
                    else:
                        events.append(max(job.arrival, self.compute_end))
                target = min(event for event in events if event > now)
            self.advance(target - now)

    def close(self):
        with self._changed:
            self._closed = True
            self.jobs.clear()
            self._changed.notify_all()
        if self._worker is not None:
            self._worker.join()


class PoseTimeline:
    """Position samples indexed by episode time. Outside motion, hold position."""

    def __init__(self, position):
        self.ends = [0.0]
        self.segments = [(0.0, [(0.0, list(position))])]

    def append(self, start, end, start_pose, end_pose, samples=()):
        points = [(start, list(start_pose))]
        for timestamp, position in samples:
            if points[-1][0] < timestamp < end:
                points.append((timestamp, list(position)))
        if end > start:
            points.append((end, list(end_pose)))
        self.ends.append(end)
        self.segments.append((start, points))

    def at(self, timestamp):
        segment = bisect_left(self.ends, timestamp)
        if segment == len(self.ends):
            return self.segments[-1][1][-1][1], False
        start, points = self.segments[segment]
        if timestamp < start:
            return self.segments[segment - 1][1][-1][1], False
        i = bisect_left([point[0] for point in points], timestamp)
        if i == 0 or points[i][0] == timestamp:
            return points[i][1], False
        t0, p0 = points[i - 1]
        t1, p1 = points[i]
        alpha = (timestamp - t0) / (t1 - t0)
        return [a + alpha * (b - a) for a, b in zip(p0, p1)], True


def evaluate(*args, **kwargs):
    for _ in iter_evaluate(*args, **kwargs):
        raise RuntimeError("Interactive runtime requires an explicit action controller")


def iter_evaluate(model_wrapper, assist, eval_env, eval_save_dir, profile_log_path, summary_path,
                  bandwidth_trace, enable_comm_delay, chunk_waypoints=5, mode='continuous', *,
                  rule_scheduler=None, match_scheduler=None, ncn_client=None, training=False,
                  batch_selector=None, save_trajectories=True):
    from src.vlnce_src.continue_eval import ContinuousEpisodeState
    from src.vlnce_src.terminal_service import WaypointBuffer, connect_terminal
    terminal = connect_terminal() if mode != "stopgo" else None
    if mode == 'match':
        from src.vlnce_src.match_runtime import MatchEpisode
        ncn_bandwidth_bps = float(args.ncn_bandwidth_threshold_mbps) * 1_000_000.0
        if not np.isfinite(ncn_bandwidth_bps) or ncn_bandwidth_bps < 0:
            raise ValueError("NCN bandwidth threshold must be finite and nonnegative")
    model_wrapper.eval()
    summaries = []
    with open(profile_log_path, 'w') as fp:
        while True:
            batches = batch_selector() if batch_selector is not None else eval_env.next_minibatch()
            if batches is None:
                break
            for retry_i in range(3):
                planner = None
                buffer = None
                try:
                    b = batches[0]
                    state = ContinuousEpisodeState(b, eval_env, assist, ignore_tiny_diff=True)
                    clock = FastEvalClock(args.fast_eval, args.fast_eval_speedup)
                    clock.reset(eval_env.initial_obs_latency_ms)
                    bandwidth_trace.reset_for_episode(b['seq_name'])
                    asynchronous = mode in ('continuous', 'random', 'rule', 'match')
                    planner_type = NavigationEdgePlanner if asynchronous else AsyncEdgePlanner
                    planner = planner_type(model_wrapper, bandwidth_trace, enable_comm_delay, clock)
                    capture_request = capture_observation if asynchronous else capture
                    planner.capture_observation = capture_request
                    step = 0
                    buffer = WaypointBuffer(terminal, clock, uuid.uuid4().hex, f"{args.random_seed}:{b['seq_name']}")
                    active = None
                    pose_history = PoseTimeline(state.current_sim_pose()) if asynchronous else None
                    state._last_capture_logical_ms = eval_env.initial_obs_latency_ms

                    log_lock = Lock()

                    def write(r):
                        r.update(seq_names=[b['seq_name']], map_names=[b['map_name']], evaluation_method=mode)
                        with log_lock:
                            fp.write(json.dumps(r) + '\n')
                            fp.flush()
                    if hasattr(bandwidth_trace, "active_file"):
                        write(dict(record_type="episode_network", trace=bandwidth_trace.active_file,
                                   trace_start_second=bandwidth_trace.active_start, **clock.metadata()))
                    planner.bind_state(state, write)
                    planner.control_step = lambda: step

                    match = (MatchEpisode(match_scheduler, ncn_client, state, clock, planner, write)
                             if mode == 'match' else None)

                    def request(reason, reuse=None):
                        nonlocal active
                        obs = reuse if reuse is not None else capture_request(state, clock)
                        if state.dones[0]:
                            return False
                        snap = state.build_snapshot(0, step, obs, 0.0)
                        if mode == 'stopgo' and reason == 'initial':
                            snap.assist_notice = None
                        if match is not None:
                            submitted_ms = clock.now_ms
                            bw = bandwidth_trace.bandwidth_at_ms(submitted_ms)
                            if ncn_client and enable_comm_delay and match.initialized and bw < ncn_bandwidth_bps:
                                if reason != 'ncn_recovery':
                                    match.enter_ncn()
                                    buffer.replace([])
                                    active = None
                                    state._boundary_obs_ms = None
                                return False
                            if not match.initialized:
                                reason = 'match_initial'
                            planner.submit(snap, reason, bandwidth=bw, submitted_ms=submitted_ms)
                        else:
                            planner.submit(snap, reason)
                        return True

                    if match is not None:
                        planner.retry_request = lambda: request('timeout_retry')

                    def should_correct(r):
                        if match is None or not match.initialized or match.ncn_active or match.tcm.lock_active or not match.tcm.enabled:
                            return False
                        return_pose, _ = pose_history.at(r.coarse_ready_logical_ms)
                        return math.dist(return_pose, r.observation_pose) >= match.tcm.delta_cor_m

                    def apply(r, *, allow_tcm=True):
                        nonlocal active
                        if r is None:
                            return False
                        if not r.refined_waypoints:
                            if match is not None and match.ncn_active:
                                write(dict(record_type='ncn_recovery_empty', request_id=r.request_id,
                                           **clock.metadata()))
                                return False
                            raise RuntimeError(f'Edge returned an empty trajectory for request {r.request_id}')
                        fields = {}
                        if pose_history is not None:
                            return_ms = r.ready_logical_ms if mode == "rule" else getattr(r, "coarse_ready_logical_ms", r.ready_logical_ms)
                            return_pose, interpolated = pose_history.at(return_ms)
                            fields.update(
                                action_age_ms=max(0.0, return_ms - r.observation_logical_ms),
                                coarse_ready_logical_ms=return_ms,
                                state_drift_m=math.dist(return_pose, r.observation_pose),
                                return_pose=return_pose, return_pose_interpolated=interpolated,
                                observation_pose=r.observation_pose, observation_logical_ms=r.observation_logical_ms,
                                application_pose=state.current_sim_pose(), edge_service_ms=r.edge_service_ms,
                            )
                            if match is not None and allow_tcm and match.initialized:
                                original_result = r
                                early_coarse = clock.now_ms < r.ready_logical_ms
                                r, tcm_fields = match.correct(r, return_pose)
                                fields.update(tcm_fields)
                                if r is None:
                                    return False
                                if early_coarse:
                                    if r is original_result:
                                        planner.advance(max(0.0, r.ready_logical_ms - clock.now_ms))
                                    else:
                                        fields["original_trajectory_ready_logical_ms"] = original_result.ready_logical_ms
                                        r.ready_logical_ms = clock.now_ms
                                if tcm_fields.get('trajcorr_refresh_obs_ms') is not None:
                                    state._boundary_obs_ms = None
                            fields['result_applied_logical_ms'] = clock.now_ms
                        buffer.replace(r.refined_waypoints)
                        active = r
                        write(dict(record_type='decision', request_id=r.request_id,
                                   submitted_after_exec_step=r.submitted_step,
                                   result_ready_logical_ms=r.ready_logical_ms, result_applied_exec_step=step,
                                   refined_waypoints=r.refined_waypoints, hover_wait_ms=0.0, obs_latency_ms=r.obs_latency_ms,
                                   groundingdino_latency_ms=0.0, **fields, **clock.metadata()))
                        return True

                    def wait(*, recovery=False):
                        start = clock.now_ms
                        result = (planner.wait_result(retry=not recovery, coarse_predicate=should_correct if match is not None and not recovery else None)
                                  if asynchronous else planner.wait_result())
                        write(dict(record_type='decision', hover_wait_ms=clock.now_ms - start, **clock.metadata()))
                        return apply(result, allow_tcm=not recovery)

                    request('initial', eval_env.initial_obs_latency_ms)
                    if not state.dones[0]:
                        wait()
                    initial_result = active
                    if match is not None:
                        match.initialized = initial_result is not None
                    budget = int(args.max_control_steps)
                    if mode == 'stopgo':
                        budget = min(budget, int(args.maxWaypoints) * 5)
                    while not state.dones[0] and step < budget:
                        if mode != 'stopgo' and (match is None or not match.ncn_active):
                            result = planner.poll_result()
                            if result is None and match is not None:
                                result = planner.poll_coarse_for_correction(should_correct)
                            apply(result)
                        if mode != 'rule' and (match is None or not (match.ncn_active or match.tcm.lock_active)):
                            planner.retry_expired()
                        if state.dones[0]:
                            break
                        if match is not None and match.decisions >= int(args.scheduler_max_steps):
                            match.terminal_reason = 'scheduler_budget'
                            break

                        ncn_fields = {}
                        source = 'waypoint'
                        if match is not None:
                            if match.ncn_active:
                                source = 'ncn'
                                target, ncn_fields = match.ncn_action()
                                if target is None:
                                    break
                            elif match.tcm.lock_active:
                                source = 'tcm'
                            else:
                                remaining = buffer.remaining
                                selection = None
                                if training:
                                    observation, mask = match.policy_inputs(remaining, active)
                                    selection = yield dict(observation=observation, mask=mask,
                                                           ne=state._calculate_distance_from_position(state.current_sim_pose()),
                                                           logical_ms=clock.now_ms, requests=planner.next_id,
                                                           terminal=False, uuid=b["seq_name"])
                                send, move = match.decide(remaining, active, selected=selection)
                                if send:
                                    request('ahs', getattr(state, '_boundary_obs_ms', None))
                                state._boundary_obs_ms = None
                                if match.ncn_active:
                                    continue
                                if state.dones[0]:
                                    break
                                if not move:
                                    if planner.has_applicable_inflight():
                                        wait()
                                    else:
                                        planner.advance(1000)
                                    continue
                        elif mode == 'rule':
                            remaining = buffer.remaining
                            with planner._changed:
                                pending = [job.snapshot for job in planner.jobs
                                           if job.snapshot.request_id > planner._latest_applied_id]
                                reference = max(pending, key=lambda snap: snap.request_id, default=None)
                            space_shift = (math.dist(reference.observation_pose, state.current_sim_pose())
                                           if reference is not None else 0.0)
                            reason, move = buffer.rule_decision(space_shift)
                            reuse = getattr(state, '_boundary_obs_ms', None)
                            if reason:
                                request(reason, reuse)
                            if state.dones[0]:
                                break
                            planner.retry_expired(replacement_submitted=reason is not None)
                            if state.dones[0]:
                                break
                            if not move and not planner.has_applicable_inflight():
                                planner.advance(1000)
                                reason = 'hover_refresh'
                                request(reason)
                            state._boundary_obs_ms = None
                            if state.dones[0]:
                                break
                            action = 'CONTINUE' if move else 'STOP'
                            action += '_AND_REQUEST' if reason else '_ONLY'
                            write(dict(
                                record_type='scheduler', scheduler_action=action,
                                control_step=step, buffer_remaining=remaining,
                                state_drift_m=space_shift, request_reason=reason,
                                shift_request_id=reference.request_id if reference else None,
                                **clock.metadata(),
                            ))
                            if not move:
                                wait()
                                continue
                        elif mode == 'random':
                            decision = buffer.random_decision()
                            action = decision.action
                            if decision.request:
                                reuse = getattr(state, '_boundary_obs_ms', None)
                                request('random', reuse)
                            state._boundary_obs_ms = None
                            if state.dones[0]:
                                break
                            move = decision.move
                            write(dict(record_type='scheduler', scheduler_action=action, control_step=step, buffer_remaining=max(0, buffer.remaining), duration_ms=None if move else decision.idle_ms, **clock.metadata()))
                            if not move:
                                if planner.has_applicable_inflight():
                                    wait()
                                else:
                                    planner.advance(1000)
                                continue
                        elif buffer.remaining == 0:
                            wait()
                            continue
                        if source != 'ncn':
                            target = buffer.take()
                        start_pose = state.current_sim_pose()
                        action_start = clock.now_ms
                        start = time.perf_counter()
                        if source == 'ncn':
                            eval_env.makeAeroDPOActions([target])
                        else:
                            eval_env.makeActionsChunk([[target]], target_idx=1)
                        timing = action_timing(eval_env, (time.perf_counter() - start) * 1000, clock.enabled)
                        clock.advance_action(timing['action_sim_time_ms'], timing['action_wall_time_ms'])
                        action_end = clock.now_ms
                        step += 1
                        state.sync_runtime_status_from_sim()
                        if pose_history is not None:
                            end_pose = state.current_sim_pose()
                            samples = (eval_env.last_action_timings or [{}])[0].get('pose_samples', ())
                            timed = ((action_start + t if clock.enabled else clock.logical_at_perf(t), p)
                                     for t, p in samples)
                            pose_history.append(action_start, clock.now_ms, start_pose, end_pose, timed)
                        obs = None
                        if source == 'ncn':
                            if not state.dones[0]:
                                ncn_fields['ncn_evaluation_obs_ms'] = capture(state, clock)
                            ne_start = time.perf_counter()
                            match.evaluate_ncn_step(ncn_fields['ncn_stop'])
                            clock.advance_blocking((time.perf_counter() - ne_start) * 1000.0)
                        elif not state.dones[0]:
                            obs = check_evaluation(state, model_wrapper, clock, step, write, account_ne=asynchronous)
                        state._boundary_obs_ms = obs
                        flight_fields = {'action_eval_time_ms': timing['airsim_action_latency_ms']}
                        write(dict(record_type='execution', exec_step=step, executed_waypoints=1,
                                   control_source=source, action_start_logical_ms=action_start,
                                   action_end_logical_ms=action_end, action_sim_time_ms=timing['action_sim_time_ms'],
                                   action_wall_time_ms=timing['action_wall_time_ms'],
                                   trajectory_length_m=eval_env.control_path_lengths_m[0],
                                   execution_post_obs_latency_ms=0.0, execution_post_dino_latency_ms=0.0,
                                   **ncn_fields, **flight_fields, **clock.metadata()))
                        if state.dones[0] or step >= budget:
                            break
                        if source == 'tcm':
                            buffer.replace(match.after_tcm_step(buffer.remaining_points()), preserve_consumed=True)
                        elif source == 'ncn':
                            bw = bandwidth_trace.bandwidth_at_ms(clock.now_ms)
                            if bw >= ncn_bandwidth_bps and request('ncn_recovery') and wait(recovery=True):
                                match.recover()
                        if mode == 'continuous' and request_due(step, chunk_waypoints):
                            request('periodic', obs)
                            state._boundary_obs_ms = None
                        if mode == 'stopgo' and step % 5 == 0:
                            buffer.replace([])
                            request('periodic', obs)
                            if not state.dones[0]:
                                wait()
                    if getattr(state, '_last_capture_step', 0) != step:
                        done = state.dones[0]
                        capture_request(state, clock)
                        state.dones[0] = state.dones[0] or done
                    state.dones[0] = True
                    if save_trajectories:
                        state.maybe_finalize(force=True)
                    initial = (dict(
                        initial_uplink_start_logical_ms=initial_result.submitted_logical_ms,
                        initial_uplink_latency_ms=initial_result.uplink_latency_ms,
                        initial_uplink_payload_bits=initial_result.uplink_payload_bits,
                        initial_uplink_payload_mb=initial_result.uplink_payload_mb,
                        initial_uplink_bandwidth_mbps=initial_result.uplink_bandwidth_mbps,
                    ) if initial_result is not None else {})
                    end = dict(record_type='episode_end', timing_contract='episode_logical_v2',
                               control_steps=step, episode_latency_ms=clock.now_ms,
                               success=bool(state.success), oracle_success=bool(state.oracle_success),
                               collision=bool(state.collisions[0]),
                               final_ne_m=state._calculate_distance_from_position(state.current_sim_pose()),
                               initial_obs_latency_ms=eval_env.initial_obs_latency_ms,
                               trajectory_length_m=eval_env.control_path_lengths_m[0],
                               **initial, **state.cr_state.metadata(), **clock.metadata())
                    if match is not None:
                        end.update(match.metrics())
                    write(end)
                    summaries.append(end)
                    if training:
                        yield dict(terminal=True, ne=end["final_ne_m"], logical_ms=clock.now_ms,
                                   requests=planner.next_id, metrics=end, uuid=b["seq_name"])
                    break
                except Exception as error:
                    from utils.logger import logger
                    logger.exception(f"Evaluation attempt {retry_i + 1} failed for {b['seq_name']}: {error}")
                    if training or retry_i == 2:
                        raise
                    if planner is not None:
                        planner.close()
                        planner = None
                    eval_env._changeEnv(need_change=True)
                finally:
                    if planner is not None:
                        planner.close()
                    if buffer is not None:
                        buffer.close()
    with open(summary_path, 'w') as f:
        json.dump(dict(episodes=summaries), f, indent=2)
