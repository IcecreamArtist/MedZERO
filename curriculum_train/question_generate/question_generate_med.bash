#!/bin/bash

# Usage:
#   bash question_generate/question_generate_med.bash \
#       <curriculum_agent_path> <num_samples> <experiment_name> [gpu_ids]
#
#   gpu_ids: comma-separated GPU IDs, e.g. "2,3" (default: "0,1")

model_name=$1
num_samples=$2
save_name=$3
# ↓↓↓ 新增：第4个参数接收 GPU IDs，默认 "0,1"
gpu_ids=${4:-"0,1"}
seed="${MEDZERO_SEED:-1}"
num_options="${MED_NUM_OPTIONS:-10}"

export VLLM_DISABLE_COMPILE_CACHE=1

# ↓↓↓ 新增：将 "X,Y" 拆分为 gpu0 和 gpu1，suffix 保持 0/1 不变
gpu0=$(echo "$gpu_ids" | cut -d',' -f1)
gpu1=$(echo "$gpu_ids" | cut -d',' -f2)

# ↓↓↓ 修改：用变量替换硬编码的 GPU ID
CUDA_VISIBLE_DEVICES=$gpu0 python -m question_generate.question_generate_med \
    --model "$model_name" --suffix 0 --num_samples "$num_samples" \
    --seed "$seed" \
    --num_options "$num_options" \
    --save_name "$save_name" --gpu_memory_utilization 0.6 &

CUDA_VISIBLE_DEVICES=$gpu1 python -m question_generate.question_generate_med \
    --model "$model_name" --suffix 1 --num_samples "$num_samples" \
    --seed "$seed" \
    --num_options "$num_options" \
    --save_name "$save_name" --gpu_memory_utilization 0.6 &

wait