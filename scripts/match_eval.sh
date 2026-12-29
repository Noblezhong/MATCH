#!/usr/bin/env bash
# MATCH evaluator with AeroDPO NCN served by Jetson.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${TRAVELUAV_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"
SIMULATOR_TOOL_PORT="${SIMULATOR_TOOL_PORT:-25000}"
DDP_MASTER_PORT="${DDP_MASTER_PORT:-20008}"
RUN_ID="${RUN_ID:-$(date +%m%d-%H%M)}"

DATASET_PATH="${DATASET_PATH:-/HDD2/TravelUAV_dataset/TravelUAV_data}"
EVAL_JSON_PATH="${EVAL_JSON_PATH:-${DATASET_PATH}/data/uav_dataset/seen_valset.json}"
EVAL_SAVE_PATH="${EVAL_SAVE_PATH:-${ROOT_DIR}/eval_match_ncn_${RUN_ID}}"
SCHEDULER_MODEL_PATH="${SCHEDULER_MODEL_PATH:-}"
# With MATCH_TERMINAL_HOST, load PPO on Jetson. Set MATCH_AHS_BACKEND=local for local checkpoint replay.

export NCN_DISABLE_BITSANDBYTES="${NCN_DISABLE_BITSANDBYTES:-1}"
export PYTHONPATH="${ROOT_DIR}/tools/ncn_python_shim${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${NCN_CONDA_ENV:-}" ]]; then
  # Optional, so hosts that already activated their environment keep working.
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  source "${CONDA_SH:-/home/zt/miniconda3/etc/profile.d/conda.sh}"
  conda activate "${NCN_CONDA_ENV}"
fi
cd "${ROOT_DIR}"

exec env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PYTHON_BIN}" -u src/vlnce_src/match_eval.py \
  --run_type eval --name MATCH --gpu_id "${GPU_ID}" --simulator_tool_port "${SIMULATOR_TOOL_PORT}" \
  --DDP_MASTER_PORT "${DDP_MASTER_PORT}" --batchSize 1 --always_help True --use_gt True \
  --max_control_steps 1000 --scheduler_max_steps 2000 --max_episodes_per_scene 80 \
  --enable_comm_delay True --fast_eval True --fast_eval_speedup 10 --chunk_waypoints 5 \
  --trajcorr_mode "${TCM_MODE:-on}" --trajcorr_state_shift_threshold_m "${TCM_SHIFT_THRESHOLD_M:-2.5}" --enable_ncn "${ENABLE_NCN:-True}" \
  --ncn_bandwidth_threshold_mbps "${NCN_BANDWIDTH_THRESHOLD_MBPS:-25}" \
  --ncn_max_consecutive_actions "${NCN_MAX_ACTIONS:-200}" \
  --comm_trace_csv_path "${COMM_TRACE_CSV_PATH:-${ROOT_DIR}/bandwidth/ucc4g_bandwidth_trace.csv}" \
  --scheduler_model_path "${SCHEDULER_MODEL_PATH}" \
  --dataset_path "${DATASET_PATH}" --eval_save_path "${EVAL_SAVE_PATH}" \
  --model_path "${EDGE_MODEL_PATH:-${ROOT_DIR}/Model/LLaMA-UAV/work_dirs/llama-uav-7b}" \
  --model_base "${EDGE_MODEL_BASE:-${ROOT_DIR}/Model/LLaMA-UAV/model_zoo/vicuna-7b-v1.5}" \
  --vision_tower "${EDGE_VISION_TOWER:-${ROOT_DIR}/Model/LLaMA-UAV/model_zoo/LAVIS/eva_vit_g.pth}" \
  --image_processor "${EDGE_IMAGE_PROCESSOR:-${ROOT_DIR}/Model/LLaMA-UAV/llamavid/processor/clip-patch14-224}" \
  --traj_model_path "${TRAJ_MODEL_PATH:-${ROOT_DIR}/Model/LLaMA-UAV/work_dirs/traveluav-traj-model}" \
  --groundingdino_config "${GROUNDINGDINO_CONFIG:-${ROOT_DIR}/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py}" \
  --groundingdino_model_path "${GROUNDINGDINO_MODEL_PATH:-${ROOT_DIR}/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth}" \
  --eval_json_path "${EVAL_JSON_PATH}" \
  --map_spawn_area_json_path "${MAP_SPAWN_PATH:-${DATASET_PATH}/data/meta/map_spawnarea_info.json}" \
  --object_name_json_path "${OBJECT_NAME_PATH:-${DATASET_PATH}/data/meta/object_description.json}" "$@"
