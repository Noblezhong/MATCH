"""MATCH entry point using the shared continuous evaluation loop."""
import os
import time

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from assist import Assist
from src.common.param import args, data_args, model_args
from src.model_wrapper.profile_travel_llm import ProfileTravelModelWrapper
from src.vlnce_src.closeloop_util import CheckPort, initialize_env_eval, is_dist_avail_and_initialized, setup
from src.vlnce_src.comm_delay import BandwidthTrace, default_trace_path
from src.vlnce_src.continuous_runtime import evaluate
from src.vlnce_src.dino_monitor_online import DinoMonitor
from src.vlnce_src.fast_eval_time import as_bool, configure_fast_eval_output
from src.vlnce_src.ncn_service import JetsonNCNClient
from src.vlnce_src.trajcorr_apply import TrajcorrMixin
from src.vlnce_src.terminal_service import connect_terminal


class MatchProfileTravelModelWrapper(TrajcorrMixin, ProfileTravelModelWrapper):
    def __init__(self, model_args, data_args, terminal=None):
        self.terminal = terminal
        super().__init__(model_args, data_args, load_trajectory=terminal is None)

    def run_profiled(self, inputs, episodes, rot_to_targets):
        if self.terminal is None:
            return super().run_profiled(inputs, episodes, rot_to_targets)
        self._sync_cuda()
        start = time.perf_counter()
        coarse = self.run_llm_model(inputs)
        self._sync_cuda()
        vlm_ms = (time.perf_counter() - start) * 1000.
        goals = self.coarse_to_world_goals(episodes, coarse, rot_to_targets)
        points, terminal_ms, transport_ms = [], 0., 0.
        for episode, vector, rotation in zip(episodes, coarse, rot_to_targets):
            first, last = episode[0], episode[-1]
            first_rot = np.asarray(first["sensors"]["imu"]["rotation"])
            last_rot = np.asarray(last["sensors"]["imu"]["rotation"])
            local = last_rot.T @ first_rot @ (np.asarray(rotation) @ vector if rotation is not None else vector)
            rgb = next(item["rgb"][0] for item in reversed(episode) if "rgb" in item)
            trajectory, service, wall = self.terminal.trajectory(rgb, local, last["sensors"]["state"]["position"], last_rot)
            points.append(trajectory)
            terminal_ms += service
            transport_ms += max(0., wall - service)
        return np.asarray(points), dict(llm_latency_ms=vlm_ms, traj_latency_ms=terminal_ms,
                                       llm_output=coarse.tolist(), coarse_local=coarse.tolist(),
                                       coarse_goal_world=goals, transport_ms=transport_ms)

    def regenerate_trajectory(self, episodes, front_rgb, coarse_goal_world, coarse_local, observation_pose):
        if self.terminal is None:
            return super().regenerate_trajectory(episodes, front_rgb, coarse_goal_world, coarse_local, observation_pose)
        last = episodes[0][-1]
        pose = last["sensors"]["state"]["position"]
        rotation = last["sensors"]["imu"]["rotation"]
        trajectory, profile, service, wall = self.terminal.correct_trajectory(
            front_rgb, pose, rotation, coarse_goal_world, coarse_local, observation_pose)
        return [trajectory], dict(trajcorr_latency_ms=service, transport_ms=max(0., wall-service),
                                  virtual_goal_world=profile["virtual_goal_world"][0],
                                  original_coarse_norm_m=profile["original_coarse_norm_m"][0],
                                  trajcorr_coarse_norm_m=profile["trajcorr_coarse_norm_m"][0],
                                  p5_to_virtual_goal_m=profile["p5_to_virtual_goal_m"][0])



def main():
    label = os.getenv("MATCH_EVAL_LABEL", "match")
    if label == "ahs_only":
        args.trajcorr_mode = "off"
        args.enable_ncn = False
    terminal = connect_terminal()
    if terminal is None and not args.scheduler_model_path:
        raise ValueError("--scheduler_model_path or MATCH_TERMINAL_HOST is required for MATCH")
    ncn = None
    if as_bool(args.enable_ncn):
        ncn = JetsonNCNClient(os.getenv("NCN_HOST", "192.168.105.13"), int(os.getenv("NCN_PORT", "29113")))
        ncn.check_ready()

    configure_fast_eval_output(args, label)
    profile_dir = Path(args.eval_save_path) / "profile_logs"
    profile_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = os.getenv("MATCH_NETWORK_PAIRS")
    if pairs_path:
        from src.vlnce_src.comm_delay import EpisodeBandwidthTrace
        trace = EpisodeBandwidthTrace(pairs_path, os.environ["MATCH_TRACE_ROOT"])
    else:
        trace = BandwidthTrace(args.comm_trace_csv_path or default_trace_path(), cycle=True)
    setup()
    if not CheckPort():
        raise RuntimeError("AirSim simulator tool is unavailable")
    env = initialize_env_eval(args.dataset_path, args.eval_save_path, args.eval_json_path)
    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()
    args.DistributedDataParallel = False

    model = MatchProfileTravelModelWrapper(model_args=model_args, data_args=data_args, terminal=terminal)
    model.dino_moinitor = DinoMonitor.get_instance()
    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)
    backend = os.getenv("MATCH_AHS_BACKEND", "terminal" if terminal is not None else "local")
    if backend == "terminal":
        if terminal is None:
            raise ValueError("Terminal AHS requires MATCH_TERMINAL_HOST")
        if args.scheduler_model_path:
            raise ValueError("Load the checkpoint on Jetson or explicitly set MATCH_AHS_BACKEND=local")
        scheduler = terminal
    elif backend == "local" and args.scheduler_model_path:
        from sb3_contrib import MaskablePPO
        scheduler = MaskablePPO.load(args.scheduler_model_path, device="cpu")
        if getattr(scheduler, "ahs_state_version", None) != 2:
            raise ValueError("AHS checkpoint must use the current state contract")
    else:
        raise ValueError("Choose terminal or local with --scheduler_model_path")
    evaluate(
        model, assist, env, args.eval_save_path, profile_dir / f"{label}_{args.make_dir_time}.jsonl",
        profile_dir / f"{label}_{args.make_dir_time}_summary.json", trace,
        as_bool(args.enable_comm_delay), mode="match", match_scheduler=scheduler, ncn_client=ncn,
    )


if __name__ == "__main__":
    main()
