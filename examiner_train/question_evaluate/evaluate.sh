#!/bin/bash

model_name=$1
save_name=$2
# 可选第 3 参数: 两张卡逗号分隔，覆盖 AGENT0_GPUS（默认 0,1）
_GPU_PAIR="${3:-${AGENT0_GPUS:-0,1}}"
IFS=',' read -r G0 G1 <<< "${_GPU_PAIR// /}"

pids=()

CUDA_VISIBLE_DEVICES=${G0} python question_evaluate/evaluate.py --model $model_name --suffix 0 --save_name $save_name &
pids[0]=$!
CUDA_VISIBLE_DEVICES=${G1} python question_evaluate/evaluate.py --model $model_name --suffix 1 --save_name $save_name &
pids[1]=$!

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
