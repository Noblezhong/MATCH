#!/usr/bin/env bash
# Launch a training or validation stage against the shared MATCH runtime.
set -euo pipefail
ppo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
match_root="${MATCH_ROOT:-/code/MATCH}"
: "${AHS_DATA_DIRECTORY:?Set the generated data pool directory}"
: "${AHS_RUN_DIRECTORY:?Set the training output directory}"
: "${DATASET_PATH:?Set the TravelUAV dataset root}"
: "${MODEL_DIRECTORY:?Set the LLaMA-UAV model directory}"
: "${SIMULATOR_TOOL_PORT:?Set the dedicated UE port}"
: "${MATCH_TERMINAL_HOST:?Set Jetson host}"
mkdir -p "$AHS_RUN_DIRECTORY"
export MATCH_RUNTIME_CONFIG_DIR="$AHS_RUN_DIRECTORY/vision"
export MATCH_ROOT="$match_root"
export MATCH_TERMINAL_PORT="${MATCH_TERMINAL_PORT:-29121}"
export PYTHONPATH="$match_root/tools/ncn_python_shim${PYTHONPATH:+:$PYTHONPATH}"
exec "$ppo_root/scripts/train_ahs.sh" \
 --run_type eval --name AHS --gpu_id 0 --batchSize 1 \
 --simulator_tool_host "${SIMULATOR_TOOL_HOST:-192.168.105.18}" \
 --simulator_tool_port "$SIMULATOR_TOOL_PORT" --DDP_MASTER_PORT "${DDP_MASTER_PORT:-20011}" \
 --always_help True --use_gt True --enable_comm_delay True --fast_eval True --fast_eval_speedup 10 \
 --trajcorr_mode off --enable_ncn False --max_control_steps 1000 --scheduler_max_steps 2000 \
 --max_episodes_per_scene 80 --dataset_path "$DATASET_PATH" --eval_save_path "$AHS_RUN_DIRECTORY" \
 --eval_json_path "$AHS_DATA_DIRECTORY/train_online.json" \
 --map_spawn_area_json_path "$DATASET_PATH/data/meta/map_spawnarea_info.json" \
 --object_name_json_path "$DATASET_PATH/data/meta/object_description.json" \
 --model_path "$MODEL_DIRECTORY/work_dirs/llama-uav-7b" \
 --model_base "$MODEL_DIRECTORY/model_zoo/vicuna-7b-v1.5" \
 --vision_tower "$MODEL_DIRECTORY/model_zoo/LAVIS/eva_vit_g.pth" \
 --image_processor "$MODEL_DIRECTORY/llamavid/processor/clip-patch14-224" \
 --traj_model_path "$MODEL_DIRECTORY/work_dirs/traveluav-traj-model" \
 --groundingdino_config "$match_root/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
 --groundingdino_model_path "$match_root/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth" \
 --project_prefix "$AHS_RUN_DIRECTORY" "$@"
