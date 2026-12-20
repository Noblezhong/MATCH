#!/usr/bin/env bash
# The AHS-only ablation uses the MATCH runtime and disables TCM/NCN.
set -euo pipefail
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MATCH_EVAL_LABEL=ahs_only
exec bash "$root_dir/scripts/match_eval.sh" --trajcorr_mode off --enable_ncn False "$@"
