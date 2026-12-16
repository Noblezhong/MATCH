"""MATCH entry point using the shared continuous evaluation loop."""
import os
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


class MatchProfileTravelModelWrapper(TrajcorrMixin, ProfileTravelModelWrapper):
    pass


def main():
    from stable_baselines3 import PPO
    from src.vlnce_src.drl_ac_policy import SplitACPolicy  # Required by saved Pilot11 models.

    if not args.scheduler_model_path:
        raise ValueError("--scheduler_model_path is required for MATCH")
    ncn = None
    if as_bool(args.enable_ncn):
        ncn = JetsonNCNClient(os.getenv("NCN_HOST", "192.168.105.13"), int(os.getenv("NCN_PORT", "29113")))
        ncn.check_ready()

    configure_fast_eval_output(args, "match")
    profile_dir = Path(args.eval_save_path) / "profile_logs"
    profile_dir.mkdir(parents=True, exist_ok=True)
    trace = BandwidthTrace(args.comm_trace_csv_path or default_trace_path(), cycle=True)
    setup()
    if not CheckPort():
        raise RuntimeError("AirSim simulator tool is unavailable")
    env = initialize_env_eval(args.dataset_path, args.eval_save_path, args.eval_json_path)
    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()
    args.DistributedDataParallel = False

    model = MatchProfileTravelModelWrapper(model_args=model_args, data_args=data_args)
    model.dino_moinitor = DinoMonitor.get_instance()
    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)
    scheduler = PPO.load(args.scheduler_model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    evaluate(
        model, assist, env, args.eval_save_path, profile_dir / f"match_{args.make_dir_time}.jsonl",
        profile_dir / f"match_{args.make_dir_time}_summary.json", trace,
        as_bool(args.enable_comm_delay), mode="match", match_scheduler=scheduler, ncn_client=ncn,
    )


if __name__ == "__main__":
    main()
