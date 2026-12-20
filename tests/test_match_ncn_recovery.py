"""MATCH scheduling and handoff regressions without an online simulator."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from src.vlnce_src.continuous_runtime import NavigationEdgePlanner, PoseTimeline
from src.vlnce_src.fast_eval_time import FastEvalClock
from src.vlnce_src.match_runtime import MatchEpisode
from src.vlnce_src.trajcorr_apply import TcmRuntime


class MatchHandoffTest(unittest.TestCase):
    def setUp(self):
        self.clock = FastEvalClock(True, 10)
        self.trace = NS(bandwidth_at_ms=lambda _: 40e6)
        self.planner = NavigationEdgePlanner(None, self.trace, True, self.clock)
        self.planner.control_step = lambda: 0
        self.scheduler = Mock()
        self.state = NS(current_sim_pose=lambda: [0, 0, 0], dones=[False],
                        _calculate_distance_from_position=lambda _: 25.0,
                        eval_env=NS(sim_states=[NS(oracle_success=False)]))
        self.planner.bind_state(self.state, Mock())
        self.match = MatchEpisode(self.scheduler, None, self.state, self.clock, self.planner, Mock())

    def tearDown(self):
        self.planner.close()

    def job(self, request_id, ready, *, deadline=30000):
        job = NS(snapshot=NS(request_id=request_id), result=NS(request_id=request_id, ready_logical_ms=ready),
                 started=True, deadline=deadline, arrival=1)
        self.planner.jobs.append(job)
        return job

    def test_out_of_order_old_response_cannot_replace_new_result(self):
        self.job(2, 2500)
        self.job(3, 2000)
        self.clock.advance_to(2000)
        self.assertEqual(self.planner.poll_result().request_id, 3)
        self.clock.advance_to(2500)
        self.assertIsNone(self.planner.poll_result())
        self.assertFalse(self.planner.has_applicable_inflight())

    def test_split_coarse_can_trigger_tcm_before_normal_waypoints(self):
        job = self.job(1, 2200)
        job.result.coarse_ready_logical_ms = 2000
        self.clock.advance_to(2000)
        self.assertIsNone(self.planner.poll_result())
        self.assertIsNone(self.planner.poll_coarse_for_correction(lambda _: False))
        result = self.planner.poll_coarse_for_correction(lambda _: True)
        self.assertIs(result, job.result)
        self.assertFalse(self.planner.has_applicable_inflight())

    def test_takeover_cancels_old_retries_and_keeps_edge_busy_until_end(self):
        self.job(2, 2500)
        self.planner.compute_end = 2500
        self.match.enter_ncn()
        self.assertTrue(self.match.ncn_active)
        self.assertFalse(self.planner.has_applicable_inflight())
        self.assertEqual(self.planner.compute_end, 2500)
        self.planner.retry_request = Mock()
        self.clock.advance_to(30000)
        self.assertFalse(self.planner.retry_expired())
        self.planner.retry_request.assert_not_called()
        self.match.recover()
        self.assertFalse(self.match.ncn_active)

    def test_recovery_wait_expires_with_no_retry(self):
        self.job(1, 45000)
        self.planner.retry_request = Mock()
        self.assertIsNone(self.planner.wait_result(retry=False))
        self.assertEqual(self.clock.now_ms, 30000)
        self.planner.retry_request.assert_not_called()

    def test_ahs_idle_retry_has_a_logical_second_and_then_requests(self):
        self.scheduler.predict.return_value = (1, None)
        self.assertEqual(self.match.decide(4, None), (False, False))
        self.planner.advance(1000)
        self.assertEqual(self.match.decide(4, None), (True, False))
        self.assertAlmostEqual(self.clock.now_ms, 1000, delta=5)

    def test_ahs_masks_requests_while_inflight(self):
        self.job(1, 500)
        self.scheduler.predict.return_value = (3, None)
        self.assertEqual(self.match.decide(4, None), (False, True))
        self.assertEqual(self.scheduler.predict.call_args.args[0][2], 1)
        self.assertEqual(self.scheduler.predict.call_args.kwargs["action_masks"], [False, True, False, True])
        self.scheduler.predict.return_value = (1, None)
        self.assertEqual(self.match.decide(0, None), (False, False))
        self.assertEqual(self.scheduler.predict.call_args.kwargs["action_masks"], [False, True, False, False])
        self.scheduler.predict.return_value = (2, None)
        with self.assertRaises(ValueError):
            self.match.decide(4, None)

    def test_ahs_remaining_estimate_does_not_read_future_result(self):
        job = self.job(1, 50_000)
        first, mask = self.match.policy_inputs(4, None)
        job.result.ready_logical_ms = 100
        second, other_mask = self.match.policy_inputs(4, None)
        self.assertEqual(first.tolist(), second.tolist())
        self.assertEqual(mask, other_mask)

    def test_initial_upload_resumes_after_zero_bandwidth_without_choosing_ncn(self):
        self.trace.bandwidth_at_ms = lambda _: 0
        self.trace.outage_resume_ms = lambda _: (45000.0, 40e6)
        snapshot = NS(episode=[], observation_pose=[0, 0, 0], submitted_step=0, obs_latency_ms=0)
        with patch("src.vlnce_src.continuous_runtime.estimate_uplink_payload_bits_from_episodes",
                   return_value=(0, 40e6, 0)):
            self.planner.submit(snapshot, "match_initial")
        job = self.planner.jobs[0]
        self.assertEqual(job.arrival, 46000)
        self.assertGreater(job.deadline, job.arrival)

    def test_target_lock_resume_keeps_points_ahead_of_measured_pose(self):
        lock = self.match.tcm.target_lock
        lock.begin([0, 0, 0], [2.5, 0, 0], [6, 0, 0])
        self.state.current_sim_pose = lambda: [5.9, 0, 0]
        remaining = self.match.after_tcm_step([[5.8, 0, 0], [6.0, 0, 0]])
        self.assertEqual(remaining, [[6.0, 0, 0]])
        self.assertFalse(lock.active)

    def test_tcm_uses_return_pose_and_preserves_original_return_time(self):
        runtime = TcmRuntime(True, 2.5)
        state = NS(dones=[False], current_sim_pose=lambda: [5, 0, 0],
                   record_env_output=Mock(), episode=[{}])
        env = NS(get_obs=lambda: [], get_trajcorr_front_rgb_observation=lambda: [{"rgb": [None]}])
        regenerate = Mock(return_value=([[[6, 0, 0], [7, 0, 0]]], {}))
        model = NS(regenerate_trajectory=regenerate)
        result = NS(request_id=1, observation_pose=[0, 0, 0], coarse_local=[10, 0, 0],
                    coarse_goal_world=[10, 0, 0], ready_logical_ms=11500,
                    traj_latency_ms=20, refined_waypoints=[[8, 0, 0]])
        self.clock.advance_to(12000)
        original, _ = runtime.apply_result(state, env, model, self.clock, result, return_pose=[2, 0, 0])
        self.assertIs(original, result)
        regenerate.assert_not_called()
        corrected, fields = runtime.apply_result(state, env, model, self.clock, result,
                                                 return_pose=[3, 0, 0])
        self.assertEqual(fields["state_shift_at_apply_m"], 3)
        self.assertEqual(corrected.ready_logical_ms, 11500)
        self.assertEqual(corrected.traj_latency_ms, 20)
        self.assertEqual(runtime.target_lock.lock_origin_world, [5, 0, 0])
        self.assertTrue(runtime.lock_active)

    def test_aerodpo_early_land_remains_early_after_entering_the_goal_radius(self):
        self.match.enter_ncn()
        self.match.evaluate_ncn_step(True)
        self.assertFalse(self.state.dones[0])
        self.state.eval_env.sim_states[0].oracle_success = True
        self.state._calculate_distance_from_position = lambda _: 19.0
        self.match.evaluate_ncn_step(True)
        self.assertTrue(self.state.dones[0])
        self.assertFalse(getattr(self.state, "success", False))
        self.assertEqual(self.match.terminal_reason, "ncn_early_end")

    def test_return_pose_is_interpolated_inside_action_and_fixed_during_hover(self):
        history = PoseTimeline([0, 0, 0])
        history.append(11000, 12000, [0, 0, 0], [5, 0, 0], [(11400, [2, 0, 0])])
        self.assertEqual(history.at(11500), ([2.5, 0.0, 0.0], True))
        self.assertEqual(history.at(12000), ([5, 0, 0], False))
        self.assertEqual(history.at(12500), ([5, 0, 0], False))


if __name__ == "__main__":
    unittest.main()
