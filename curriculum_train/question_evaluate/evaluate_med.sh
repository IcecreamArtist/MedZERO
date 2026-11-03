#!/bin/bash

# Usage:
#   bash question_evaluate/evaluate_med.sh \
#       <executor_model_path> <experiment_name> [gpu_ids]
#
#   gpu_ids: comma-separated GPU IDs, e.g. "2,3" (default: "0,1")

model_name=$1
save_name=$2
# ↓↓↓ 新增：第3个参数接收 GPU IDs，默认 "0,1"
gpu_ids=${3:-"0,1"}
seed="${MEDZERO_SEED:-1}"
num_options="${MED_NUM_OPTIONS:-10}"

# ↓↓↓ 新增：拆分为数组，GPU_ARRAY[0]=gpu0, GPU_ARRAY[1]=gpu1
#           suffix（循环变量 i）与物理 GPU 编号完全解耦
IFS=',' read -ra GPU_ARRAY <<< "$gpu_ids"

pids=()

for i in {0..1}; do
  # ↓↓↓ 修改：用 GPU_ARRAY[$i] 替换原来的 $i
  CUDA_VISIBLE_DEVICES=${GPU_ARRAY[$i]} python question_evaluate/evaluate_med.py \
      --model "$model_name" --suffix $i --save_name "$save_name" \
      --seed "$seed" \
      --num_options "$num_options" \
      --gpu_utilization 0.6 &
  pids[$i]=$!
done

wait ${pids[0]}
echo "Task 0 finished."

timeout_duration=3600

(
  sleep $timeout_duration
  echo "Timeout reached. Killing remaining tasks..."
  for i in {1..1}; do
    if kill -0 ${pids[$i]} 2>/dev/null; then
      kill -9 ${pids[$i]} 2>/dev/null
      echo "Killed task $i"
    fi
  done
) &

for i in {1..1}; do
  wait ${pids[$i]} 2>/dev/null
done