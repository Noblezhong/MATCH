"""Train Maskable PPO using the deployed MATCH episode runtime."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from collections import defaultdict

import gymnasium as gym
import numpy as np


class TrainingTracePool:
    def __init__(self, directory, seed, validation=False):
        from src.vlnce_src.comm_delay import BandwidthTrace
        self.root = Path(directory)
        data = json.loads((self.root / "network_manifest.json").read_text())
        self.rng = random.Random(seed)
        self.traces = {row["trace_file"]: BandwidthTrace(self.root / row["trace_file"])
                       for row in data["traces"]
                       if row["split"] == ("validation" if validation else "train")}
        self.pairs = None
        if validation:
            self.pairs = {row["uuid"]: row for row in json.loads((self.root / "validation_pairs.json").read_text())
                          if row["online_ready"]}
        self.active = None
        self.active_file = None
        self.active_start = None

    def reset_for_episode(self, uuid):
        if self.pairs is None:
            file = self.rng.choice(sorted(self.traces))
            start = self.rng.randrange(self.traces[file].sample_count)
        else:
            pair = self.pairs[uuid]
            file, start = pair["trace_file"], pair["start_second"]
        self.active_file, self.active_start = file, start
        self.active = self.traces[file]
        self.active.reset(start)

    def bandwidth_at_ms(self, ms):
        return self.active.bandwidth_at_ms(ms)

    def outage_resume_ms(self, ms):
        return self.active.outage_resume_ms(ms)


class EpisodeSampler:
    def __init__(self, environment, directory, seed, validation=False):
        self.env = environment
        self.rng = random.Random(seed)
        self.validation = validation
        self.index = 0
        self.data = {item["seq_name"]: item for item in environment.data}
        manifest = json.loads((Path(directory) / "navigation_manifest.json").read_text())
        groups = defaultdict(list)
        for row in manifest["episodes"]:
            if row["online_ready"] and row["split"] == ("validation" if validation else "train"):
                if row["uuid"] not in self.data:
                    if validation:
                        continue
                    raise ValueError(f"Missing runtime task {row['uuid']}")
                groups[(row["scene"], row["length_band"])].append(row["uuid"])
        self.groups = [sorted(v) for _, v in sorted(groups.items())]
        self.ordered = sorted(uid for group in self.groups for uid in group)
        if set(self.ordered) != set(self.data):
            raise ValueError("Runtime dataset differs from manifest")

    def __call__(self):
        if self.validation:
            if self.index >= len(self.ordered):
                return None
            uid = self.ordered[self.index]
        else:
            uid = self.rng.choice(self.rng.choice(self.groups))
        self.index += 1
        self.env.batch = [copy.deepcopy(self.data[uid])]
        self.env.VectorEnvUtil.set_batch(self.env.batch)
        return self.env.batch


class AHSRuntimeEnv(gym.Env):
    """The runtime yields one observation at each AHS decision boundary."""
    observation_space = gym.spaces.Box(0., 10., shape=(5,), dtype=np.float32)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, runtime, reward_weights, reward_log=None):
        super().__init__()
        self.runtime = runtime
        self.weights = reward_weights
        self.current = None
        self.reward_log = open(reward_log, "a", encoding="utf-8") if reward_log is not None else None

    def action_masks(self):
        return np.asarray(self.current["mask"], dtype=bool)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.current is not None and not self.current["terminal"]:
            raise RuntimeError("Cannot reset during a navigation decision")
        while True:
            self.current = next(self.runtime)
            if not self.current["terminal"]:
                return self.current["observation"], {"uuid": self.current["uuid"]}

    def step(self, action):
        previous = self.current
        action = int(action)
        if not previous["mask"][action]:
            raise ValueError(f"Invalid AHS action {action}")
        current = self.runtime.send(action)
        self.current = current
        time_cost = (current["logical_ms"] - previous["logical_ms"]) / 1000.
        request_cost = current["requests"] - previous["requests"]
        progress_reward = self.weights["progress"] * (previous["ne"] - current["ne"])
        time_penalty = self.weights["time"] * time_cost
        request_penalty = self.weights["request"] * request_cost
        terminal_reward = 0.0
        terminal = current["terminal"]
        info = dict(uuid=current["uuid"], logical_s=current["logical_ms"]/1000.,
                    time_cost_s=time_cost, request_count=request_cost)
        if terminal:
            end = current["metrics"]
            terminal_reward += (self.weights["success"] if end["success"]
                       else self.weights["oracle"] if end["oracle_success"]
                       else -self.weights["failure"])
            if end.get("cr_collision", end["collision"]):
                terminal_reward -= self.weights["collision"]
            info.update(metrics=end)
        reward = progress_reward - time_penalty - request_penalty + terminal_reward
        if self.reward_log is not None:
            self.reward_log.write(json.dumps(dict(
                uuid=current["uuid"], action=action, terminal=terminal, logical_ms=current["logical_ms"],
                progress_reward=progress_reward, time_penalty=time_penalty,
                request_penalty=request_penalty, terminal_reward=terminal_reward, reward=reward,
            )) + "\n")
            self.reward_log.flush()
        observation = np.zeros(5, dtype=np.float32) if terminal else current["observation"]
        return observation, float(reward), terminal, False, info

    def close(self):
        self.runtime.close()
        if self.reward_log is not None:
            self.reward_log.close()


def initialize_scheduler_policy(ppo, profiles, training_ids, seed, style="buffer", drift_norm_m=2.5):
    """Warm-start exploration with a simple nonblocking request policy.

    Only observations from the navigation training split are permitted.
    The actual PPO objective and action masks remain unchanged.
    """
    import torch

    if style not in ("buffer", "buffer_and_shift", "buffer_and_shift_early"):
        raise ValueError(f"Unknown scheduler initialization style: {style}")
    uses_shift = style != "buffer"
    request_threshold = {"buffer": 2, "buffer_and_shift": 3, "buffer_and_shift_early": 4}[style]
    groups = defaultdict(list)
    for profile in profiles:
        with Path(profile).open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                record = json.loads(line)
                if record.get("record_type") != "scheduler":
                    continue
                if record["seq_names"][0] not in training_ids:
                    raise ValueError(f"Warm-start observation outside training split: {profile}")
                remaining = int(record["buffer_remaining"])
                inflight = bool(record["inflight"])
                large_shift = (uses_shift
                               and record["scheduler_observation"][3] * drift_norm_m >= 3.0)
                if remaining == 0 or large_shift:
                    label = 1 if inflight else 0
                elif remaining <= request_threshold and not inflight:
                    label = 2
                else:
                    label = 3
                mask = record["scheduler_action_mask"]
                if not mask[label]:
                    raise ValueError("Warm-start policy violates the scheduler action mask")
                groups[label].append((record["scheduler_observation"], mask, label))
    if set(groups) != {0, 1, 2, 3}:
        raise ValueError(f"Warm-start data does not cover all four actions: {list(groups)}")
    rng = np.random.default_rng(seed)
    # Balance the small initialization set across action classes, preventing
    # frequent continue-only states from overwhelming request examples.
    sample_count = min(2048, min(len(rows) for rows in groups.values()))
    if sample_count < 32:
        raise ValueError("Too few training observations for a scheduler warm start")
    balanced = [row for action in sorted(groups) for row in
                (groups[action][i] for i in rng.choice(len(groups[action]), sample_count, replace=False))]
    observations = np.asarray([row[0] for row in balanced], dtype=np.float32)
    masks = np.asarray([row[1] for row in balanced], dtype=bool)
    labels = np.asarray([row[2] for row in balanced])
    policy = ppo.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.001)
    policy.set_training_mode(True)
    for _ in range(64 if uses_shift else 8):
        indices = rng.permutation(len(labels))
        for start in range(0, len(indices), 128):
            batch = indices[start:start+128]
            distribution = policy.get_distribution(policy.obs_to_tensor(observations[batch])[0],
                                                   action_masks=masks[batch])
            loss = -distribution.log_prob(torch.as_tensor(labels[batch], device=policy.device)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    policy.set_training_mode(False)
    with torch.no_grad():
        distribution = policy.get_distribution(policy.obs_to_tensor(observations)[0], action_masks=masks)
        predicted = distribution.distribution.probs.argmax(dim=1).cpu().numpy()
    return {"profiles": [str(path) for path in profiles], "style": style, "examples_per_action": int(sample_count),
            "initialization_accuracy": float(np.mean(predicted == labels))}


def main():
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from src.common.param import args, data_args, model_args
    from src.vlnce_src.match_eval import MatchProfileTravelModelWrapper
    from src.vlnce_src.continuous_runtime import iter_evaluate
    from src.vlnce_src.closeloop_util import initialize_env_eval, setup, is_dist_avail_and_initialized
    from src.vlnce_src.dino_monitor_online import DinoMonitor
    from src.vlnce_src.terminal_service import connect_terminal
    from src.vlnce_src.assist import Assist

    directory = Path(os.environ["AHS_DATA_DIRECTORY"])
    run = Path(args.eval_save_path)
    run.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        match_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        ppo_commit=subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"], text=True).strip(),
        data_directory=str(directory),
        data_hashes={name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                     for name in ("navigation_manifest.json", "network_manifest.json", "validation_pairs.json")},
        dataset_path=args.dataset_path, edge_model=model_args.model_path,
        terminal_host=os.environ.get("MATCH_TERMINAL_HOST"), terminal_port=os.environ.get("MATCH_TERMINAL_PORT"),
        ue_host=args.simulator_tool_host, ue_port=args.simulator_tool_port,
    )
    args.trajcorr_mode = "off"
    args.enable_ncn = False
    seed = int(os.getenv("AHS_SEED", "20261220"))
    terminal_scale = float(os.getenv("AHS_TERMINAL_SCALE", "1.0"))
    weights = dict(progress=float(os.getenv("AHS_PROGRESS_WEIGHT", "1.0")),
                   time=float(os.getenv("AHS_TIME_WEIGHT", "0.1")),
                   request=float(os.getenv("AHS_REQUEST_WEIGHT", "0.2")),
                   success=40. * terminal_scale, oracle=20. * terminal_scale,
                   failure=10. * terminal_scale, collision=20. * terminal_scale)
    setup()
    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()
    args.DistributedDataParallel = False
    terminal = connect_terminal()
    if terminal is None:
        raise RuntimeError("Training requires the deployed Jetson terminal")
    validate_only = os.getenv("AHS_VALIDATE_ONLY") == "1"
    validation_method = os.getenv("AHS_VALIDATION_METHOD", "match")
    if validation_method not in ("match", "rule") or (validation_method == "rule" and not validate_only):
        raise ValueError("Rule-based is supported only for fixed validation")
    validate_full_match = (
        validate_only
        and validation_method == "match"
        and os.getenv("AHS_VALIDATE_FULL_MATCH", "0") == "1"
    )
    if validate_full_match:
        args.trajcorr_mode = os.getenv("AHS_VALIDATE_TCM", "on")
        args.enable_ncn = os.getenv("AHS_VALIDATE_NCN", "1") == "1"
    if validation_method == "rule":
        from src.model_wrapper.profile_travel_llm import ProfileTravelModelWrapper
        wrapper = ProfileTravelModelWrapper(model_args, data_args)
    else:
        wrapper = MatchProfileTravelModelWrapper(model_args, data_args, terminal)
    wrapper.dino_moinitor = DinoMonitor.get_instance()
    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)
    if validate_only:
        validation_index = os.getenv("AHS_VALIDATION_INDEX", str(directory / "validation_online.json"))
        env = initialize_env_eval(args.dataset_path, str(run), validation_index)
        sampler = EpisodeSampler(env, directory, seed, validation=True)
        trace = TrainingTracePool(directory, seed, validation=True)
        policy = None
        rule_scheduler = None
        checkpoint = None
        ncn_client = None
        if validation_method == "match":
            checkpoint = os.environ["AHS_RESUME"]
            policy = MaskablePPO.load(checkpoint, device="cpu")
            if getattr(policy, "ahs_state_version", None) != 2:
                raise ValueError("AHS checkpoint does not use the current state contract")
            if validate_full_match and args.enable_ncn:
                from src.vlnce_src.ncn_service import JetsonNCNClient
                ncn_client = JetsonNCNClient(
                    os.getenv("NCN_HOST", "192.168.105.13"),
                    int(os.getenv("NCN_PORT", "29113")),
                )
                ncn_client.check_ready()
        else:
            from src.vlnce_src.rule_based_eval import RuleBasedScheduler
            rule_scheduler = RuleBasedScheduler()
        segment = str(time.time_ns())
        (run/"segments").mkdir(exist_ok=True)
        validation_config = dict(
            **provenance, checkpoint=checkpoint, index=validation_index, method=validation_method)
        if validate_full_match:
            validation_config.update(
                full_match=True,
                trajcorr_mode=args.trajcorr_mode,
                trajcorr_state_shift_threshold_m=args.trajcorr_state_shift_threshold_m,
                enable_ncn=args.enable_ncn,
                ncn_bandwidth_threshold_mbps=args.ncn_bandwidth_threshold_mbps,
            )
        (run/f"validation_config_{segment}.json").write_text(json.dumps(validation_config, indent=2))
        from src.vlnce_src.continuous_runtime import evaluate
        try:
            evaluate(wrapper, assist, env, run, run/"segments"/f"attempt_{segment}.jsonl", run/f"validation_summary_{segment}.json",
                     trace, True, mode=validation_method, match_scheduler=policy,
                     rule_scheduler=rule_scheduler, ncn_client=ncn_client,
                     batch_selector=sampler, save_trajectories=False)
        finally:
            env.delete_VectorEnvUtil()
        return
    env = initialize_env_eval(args.dataset_path, str(run), str(directory / "train_online.json"))
    sampler = EpisodeSampler(env, directory, seed)
    trace = TrainingTracePool(directory, seed)
    tag = str(time.time_ns())
    runtime = iter_evaluate(wrapper, assist, env, run, run/f"train_{tag}.jsonl",
                            run/f"train_{tag}_summary.json", trace, True, mode="match",
                            training=True, batch_selector=sampler, save_trajectories=False)
    gym_env = AHSRuntimeEnv(runtime, weights, run/f"reward_steps_{tag}.jsonl")
    checkpoint = os.getenv("AHS_RESUME")
    n_steps = int(os.getenv("AHS_ROLLOUT_STEPS", "256"))
    total_steps = int(os.getenv("AHS_TOTAL_STEPS", "10000"))
    if checkpoint:
        ppo = MaskablePPO.load(checkpoint, env=gym_env, device="cpu")
        if os.getenv("AHS_ENTROPY_COEF") is not None:
            ppo.ent_coef = float(os.environ["AHS_ENTROPY_COEF"])
        if getattr(ppo, "ahs_state_version", None) != 2:
            raise ValueError("AHS checkpoint does not use the current state contract")
        rng_path = Path(checkpoint).with_suffix(".rng.json")
        if rng_path.is_file():
            import ast
            states = json.loads(rng_path.read_text())
            sampler.rng.setstate(ast.literal_eval(states["navigation"]))
            trace.rng.setstate(ast.literal_eval(states["network"]))
            random.setstate(ast.literal_eval(states["python"]))
            torch.random.set_rng_state(torch.tensor(states["torch"], dtype=torch.uint8))
            if "numpy" in states:
                name, keys, position, has_gauss, cached = states["numpy"]
                np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
            if states.get("cuda") and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([torch.tensor(v, dtype=torch.uint8) for v in states["cuda"]])
    else:
        ppo = MaskablePPO("MlpPolicy", gym_env, n_steps=n_steps, batch_size=min(64, n_steps),
                          gamma=0.99, learning_rate=3e-4,
                          ent_coef=float(os.getenv("AHS_ENTROPY_COEF", "0.01")), seed=seed,
                          verbose=1, device="cpu")
    warmstart = getattr(ppo, "ahs_warmstart", None)
    if not checkpoint and os.getenv("AHS_WARMSTART_PROFILES"):
        profiles = json.loads(os.environ["AHS_WARMSTART_PROFILES"])
        warmstart = initialize_scheduler_policy(
            ppo, profiles, set(sampler.data), seed, os.getenv("AHS_WARMSTART_STYLE", "buffer"),
            drift_norm_m=float(args.scheduler_drift_norm_m or 2.5))
    ppo.ahs_warmstart = warmstart
    ppo.ahs_state_version = 2
    ppo.ahs_reward_weights = weights
    (run/f"training_config_{tag}.json").write_text(json.dumps(dict(**provenance, seed=seed, weights=weights,
                                n_steps=ppo.n_steps, batch_size=ppo.batch_size, gamma=ppo.gamma,
                                learning_rate=float(ppo.learning_rate), ent_coef=ppo.ent_coef,
                                total_steps=total_steps, resumed_from=checkpoint, warmstart=warmstart,
                                state_version=2, action_order=["STOP_REQUEST", "STOP_NO_REQUEST",
                                                               "CONTINUE_REQUEST", "CONTINUE_NO_REQUEST"]), indent=2))
    class RecoverableCheckpoint(CheckpointCallback):
        def _on_step(self):
            result = super()._on_step()
            if self.n_calls % self.save_freq == 0:
                path = Path(self._checkpoint_path(extension="zip")).with_suffix(".rng.json")
                save_rng(path)
            return result

    def save_rng(path):
        name, keys, position, has_gauss, cached = np.random.get_state()
        path.write_text(json.dumps(dict(navigation=repr(sampler.rng.getstate()),
                                        network=repr(trace.rng.getstate()),
                                        python=repr(random.getstate()),
                                        torch=torch.random.get_rng_state().tolist(),
                                        numpy=[name, keys.tolist(), position, has_gauss, cached],
                                        cuda=[v.tolist() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
                                        note="resume starts a new episode, not a partial flight")))

    try:
        ppo.learn(total_timesteps=total_steps, reset_num_timesteps=not bool(checkpoint),
                  callback=RecoverableCheckpoint(save_freq=max(n_steps, 1024), save_path=str(run/"checkpoints"),
                                                 name_prefix="ahs", verbose=1))
        output = run/f"ahs_{ppo.num_timesteps}_steps.zip"
        ppo.save(output)
        save_rng(output.with_suffix(".rng.json"))
    finally:
        gym_env.close()
        env.delete_VectorEnvUtil()


if __name__ == "__main__":
    main()
