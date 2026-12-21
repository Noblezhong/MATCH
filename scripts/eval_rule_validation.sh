#!/usr/bin/env bash
# Evaluate the baseline against the same independent navigation/network pairs as AHS.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${AHS_RUN_DIRECTORY:?Set Rule-based validation output directory}"
: "${AHS_DATA_DIRECTORY:?Set generated data pool directory}"
: "${MATCH_ROOT:?Set MATCH checkout}"
export AHS_VALIDATE_ONLY=1 AHS_VALIDATION_METHOD=rule
index="$AHS_DATA_DIRECTORY/validation_online.json"
mkdir -p "$AHS_RUN_DIRECTORY"
validation_count="$(python -c 'import json,sys; print(len({r["uuid"] for r in json.load(open(sys.argv[1])) if r["online_ready"]}))' "$AHS_DATA_DIRECTORY/validation_pairs.json")"
for attempt in 1 2 3 4 5; do
    missing="$(python "$repo/scripts/prepare_ahs_validation.py" --directory "$AHS_RUN_DIRECTORY" --index "$index")"
    printf '%s rule validation missing=%s attempt=%s\n' "$(date -Is)" "$missing" "$attempt"
    [[ "$missing" == 0 ]] && break
    AHS_VALIDATION_INDEX="$AHS_RUN_DIRECTORY/pending_index.json" python "$repo/scripts/airsim_watchdog.py" \
        --log "$AHS_RUN_DIRECTORY/validation_attempt_$(date +%s)_$attempt.log" --progress "$AHS_RUN_DIRECTORY" \
        -- bash "$repo/scripts/run_ahs_training.sh" || true
done
missing="$(python "$repo/scripts/prepare_ahs_validation.py" --directory "$AHS_RUN_DIRECTORY" --index "$index")"
[[ "$missing" == 0 ]]
python "$MATCH_ROOT/scripts/compute_metrics.py" --input "$AHS_RUN_DIRECTORY/validation.jsonl" \
    --eval-dir "$AHS_RUN_DIRECTORY" --method rule --expected-episodes "$validation_count" \
    --output "$AHS_RUN_DIRECTORY/metrics.json"
python - "$repo/scripts" "$AHS_RUN_DIRECTORY" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from select_ahs_checkpoints import scheduler_action_distribution
directory = Path(sys.argv[2])
distribution = scheduler_action_distribution(directory/"validation.jsonl")
(directory/"scheduler_actions.json").write_text(json.dumps(distribution, indent=2) + "\n")
print("Rule-based validation scheduler actions", distribution)
PY
