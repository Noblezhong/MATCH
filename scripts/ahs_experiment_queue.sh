#!/usr/bin/env bash
# Sequential independent seeds and validation checkpoints, resumable from complete stage artifacts.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${AHS_EXPERIMENT_ROOT:?Set PPO experiment output root}"
: "${AHS_DATA_DIRECTORY:?Set pool directory}"
: "${MATCH_ROOT:?Set MATCH checkout}"
mkdir -p "$AHS_EXPERIMENT_ROOT"
validation_count="$("${PYTHON_BIN:-python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["online_counts"]["validation"])' "$AHS_DATA_DIRECTORY/navigation_manifest.json")"
read -ra seeds <<< "${AHS_SEEDS:-20261220 20261221 20261222}"
read -ra stages <<< "${AHS_STAGES:-10000 30000 50000}"
for seed in "${seeds[@]}"; do
  previous=""
  previous_steps=0
  export AHS_SEED="$seed"
  for target in "${stages[@]}"; do
    stage_dir="$AHS_EXPERIMENT_ROOT/seed_$seed/target_$target"
    mkdir -p "$stage_dir"
    if [[ -s "$stage_dir/completed_model.txt" ]]; then
      previous="$(cat "$stage_dir/completed_model.txt")"
      [[ -s "$previous" ]] || exit 1
      previous_steps="$(basename "$previous" | sed -E 's/ahs_([0-9]+)_steps.zip/\1/')"
    else
      export AHS_RUN_DIRECTORY="$stage_dir/train"
      mkdir -p "$AHS_RUN_DIRECTORY"
      for attempt in 1 2 3; do
        checkpoint=""
        checkpoint_steps=0
        if [[ -d "$AHS_RUN_DIRECTORY/checkpoints" ]]; then
          checkpoint="$(find "$AHS_RUN_DIRECTORY/checkpoints" -name 'ahs_*_steps.zip' -print | sort -V | tail -1)"
          if [[ -n "$checkpoint" ]]; then checkpoint_steps="$(basename "$checkpoint" | sed -E 's/ahs_([0-9]+)_steps.zip/\1/')"; fi
        fi
        if [[ "$checkpoint_steps" -gt "$previous_steps" ]]; then
          resume="$checkpoint"
          resume_steps="$checkpoint_steps"
        else
          resume="$previous"
          resume_steps="$previous_steps"
        fi
        export AHS_RESUME="$resume"
        export AHS_TOTAL_STEPS="$(( target - resume_steps > 0 ? target - resume_steps : 1 ))"
        printf '%s seed=%s target=%s attempt=%s resume=%s\n' "$(date -Is)" "$seed" "$target" "$attempt" "$resume" | tee "$AHS_EXPERIMENT_ROOT/status.txt"
        if "${PYTHON_BIN:-python}" "$repo/scripts/airsim_watchdog.py" --log "$stage_dir/train_attempt_$(date +%s)_$attempt.log" --progress "$AHS_RUN_DIRECTORY" -- bash "$repo/scripts/run_ahs_training.sh"; then
          previous="$(find "$AHS_RUN_DIRECTORY" -maxdepth 1 -name 'ahs_*_steps.zip' -print | sort -V | tail -1)"
          if [[ -s "$previous" ]]; then
            printf '%s\n' "$previous" > "$stage_dir/completed_model.txt"
            previous_steps="$(basename "$previous" | sed -E 's/ahs_([0-9]+)_steps.zip/\1/')"
            break
          fi
        fi
      done
      [[ -s "$stage_dir/completed_model.txt" ]] || exit 1
    fi
    export AHS_RESUME="$previous"
    export AHS_RUN_DIRECTORY="$stage_dir/validation"
    if [[ ! -s "$AHS_RUN_DIRECTORY/metrics.json" ]]; then
      mkdir -p "$AHS_RUN_DIRECTORY"
      printf '%s validation seed=%s target=%s\n' "$(date -Is)" "$seed" "$target" | tee "$AHS_EXPERIMENT_ROOT/status.txt"
      for attempt in 1 2 3 4 5; do
        missing="$("${PYTHON_BIN:-python}" "$repo/scripts/prepare_ahs_validation.py" --directory "$AHS_RUN_DIRECTORY" --index "$AHS_DATA_DIRECTORY/validation_online.json")"
        printf '%s validation seed=%s target=%s missing=%s attempt=%s\n' "$(date -Is)" "$seed" "$target" "$missing" "$attempt" | tee "$AHS_EXPERIMENT_ROOT/status.txt"
        [[ "$missing" == 0 ]] && break
        AHS_VALIDATE_ONLY=1 AHS_VALIDATION_INDEX="$AHS_RUN_DIRECTORY/pending_index.json"           "${PYTHON_BIN:-python}" "$repo/scripts/airsim_watchdog.py" --log "$stage_dir/validation_attempt_$(date +%s)_$attempt.log"           --progress "$AHS_RUN_DIRECTORY" -- bash "$repo/scripts/run_ahs_training.sh" || true
      done
      missing="$("${PYTHON_BIN:-python}" "$repo/scripts/prepare_ahs_validation.py" --directory "$AHS_RUN_DIRECTORY" --index "$AHS_DATA_DIRECTORY/validation_online.json")"
      [[ "$missing" == 0 ]] || exit 1
      "${PYTHON_BIN:-python}" "$MATCH_ROOT/scripts/compute_metrics.py" --input "$AHS_RUN_DIRECTORY/validation.jsonl"         --eval-dir "$AHS_RUN_DIRECTORY" --method match --expected-episodes "$validation_count" --output "$AHS_RUN_DIRECTORY/metrics.json"
      "${PYTHON_BIN:-python}" - "$AHS_RUN_DIRECTORY/metrics.json" "$validation_count" <<'PY_VERIFY'
import json, sys
report = json.load(open(sys.argv[1]))
assert report["episodes"] == int(sys.argv[2]), report["episodes"]
PY_VERIFY
      [[ -s "$AHS_RUN_DIRECTORY/metrics.json" ]] || exit 1
    fi
  done
done
"${PYTHON_BIN:-python}" "$repo/scripts/select_ahs_checkpoints.py" "$AHS_EXPERIMENT_ROOT" --expected "$validation_count"
printf '%s training and validation complete\n' "$(date -Is)" > "$AHS_EXPERIMENT_ROOT/status.txt"
