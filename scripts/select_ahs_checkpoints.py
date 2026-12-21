"""Select one checkpoint per seed using independent validation only."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def validation_score(summary, weights):
    # Initial NE, the mandatory first request and initial waiting cost are
    # shared constants across policies on this fixed validation set.
    success, oracle, collision = summary["SR"], summary["OSR"], summary["CR"]
    return (-weights["progress"]*summary["NE_m"] - weights["time"]*summary["mean_logical_E2E_s"]
            - weights["request"]*summary["mean_requests"] + weights["success"]*success
            + weights["oracle"]*(oracle - success) - weights["failure"]*(1.0 - oracle)
            - weights["collision"]*collision)



def scheduler_action_distribution(profile):
    """Count policy choices separately from actions corrected at execution."""
    if not profile.is_file():
        return None
    chosen = Counter()
    executed = Counter()
    by_buffer = defaultdict(Counter)
    inflight_decisions = 0
    fallback_requests = 0
    with profile.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("record_type") != "scheduler":
                continue
            action = record["scheduler_action"]
            policy_action = record.get("ppo_action", action)
            chosen[policy_action] += 1
            executed[action] += 1
            by_buffer[str(record["buffer_remaining"])][policy_action] += 1
            inflight_decisions += bool(record.get("inflight", False))
            fallback_requests += policy_action == "STOP_NO_REQUEST" and action == "STOP_REQUEST"
    count = sum(chosen.values())
    if not count:
        return None
    return {
        "decisions": count,
        "policy_counts": dict(chosen),
        "policy_ratios": {action: amount / count for action, amount in chosen.items()},
        "executed_counts": dict(executed),
        "executed_ratios": {action: amount / count for action, amount in executed.items()},
        "policy_by_buffer_remaining": {remaining: dict(counts) for remaining, counts in sorted(by_buffer.items())},
        "fallback_stop_requests": fallback_requests,
        "inflight_decisions": inflight_decisions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    selected = []
    for seed in sorted(args.experiment.glob("seed_*")):
        choices = []
        for stage in sorted(seed.glob("target_*")):
            metrics = stage/"validation/metrics.json"
            checkpoint = stage/"completed_model.txt"
            if not metrics.is_file() or not checkpoint.is_file():
                continue
            data = json.loads(metrics.read_text())
            if data["episodes"] != args.expected:
                raise ValueError(f"Incomplete validation results: {metrics}")
            summary = data["summary"]
            configs = sorted((stage/"train").glob("training_config_*.json"))
            weights = json.loads(configs[-1].read_text())["weights"]
            model = Path(checkpoint.read_text().strip())
            if not model.is_file():
                raise FileNotFoundError(model)
            choices.append(dict(model=str(model), metrics=str(metrics), score=validation_score(summary, weights),
                                SR=summary["SR"], OSR=summary["OSR"], CR=summary["CR"],
                                E2E=summary["mean_logical_E2E_s"], NE=summary["NE_m"],
                                overlap=summary.get("flight_edge_overlap_ratio") or 0.0,
                                scheduler_actions=scheduler_action_distribution(stage/"validation/validation.jsonl")))
        if not choices:
            raise ValueError(f"No valid checkpoint for {seed}")
        asynchronous = [row for row in choices if row["OSR"] > 0 and row["overlap"] > 0.01]
        eligible = asynchronous or choices
        selected.append(dict(seed=seed.name, selected=max(eligible,key=lambda row: row["score"]),
                             selection_rule="validation reward among policies with >1% mean overlap" if asynchronous else "validation reward; no asynchronous policy observed",
                             candidates=choices))
    if not selected:
        raise ValueError("No seed evaluations available")
    (args.experiment/"selected_models.json").write_text(json.dumps(selected, indent=2)+"\n")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
