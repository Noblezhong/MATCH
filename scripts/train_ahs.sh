#!/usr/bin/env bash
set -euo pipefail
ppo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
match_root="${MATCH_ROOT:-/code/MATCH}"
cd "$match_root"
export PYTHONPATH="$match_root:$match_root/src/vlnce_src:$match_root/Model/LLaMA-UAV${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON_BIN:-python}" -u "$ppo_root/scripts/train_ahs.py" "$@"
