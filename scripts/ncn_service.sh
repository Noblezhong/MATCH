#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

weights="${NCN_WEIGHTS_DIR:-/home/zt/opt/match_ncn/weights}"
exec "${PYTHON_BIN:-python}" -u -m src.vlnce_src.ncn_service \
  --bind "${NCN_BIND:-192.168.105.13}" --client "${NCN_CLIENT_IP:-192.168.105.17}" \
  --port "${NCN_PORT:-29113}" \
  --text-model-path "$weights/language-base-q8_0.gguf" \
  --lora-model-path "$weights/aerodpo-language-lora-f16.gguf" \
  --mmproj-path "$weights/aerodpo-mmproj-bf16.gguf" \
  --local-bridge-path "${NCN_LOCAL_BRIDGE:-/home/zt/opt/match_ncn/build/libaerodpo_llamacpp_local.so}" "$@"
