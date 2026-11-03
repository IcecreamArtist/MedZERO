#!/usr/bin/env bash
# Single-GPU medical question evaluation (one vLLM / one suffix).
#
# Usage:
#   bash curriculum_train/scripts/evaluate_med_single_gpu.sh \
#     <executor_hf_path> <save_name> <cuda_device_id>
#
# Reads:  $STORAGE_PATH/generated_question/${save_name}_${MED_EVAL_SUFFIX}.json
# Writes: $STORAGE_PATH/generated_question/${save_name}_${MED_EVAL_SUFFIX}_results.json
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

model_name="${1:?executor hf path}"
save_name="${2:?save_name (same as generation)}"
gpu="${3:?cuda device id}"

: "${STORAGE_PATH:?export STORAGE_PATH}"

export CUDA_VISIBLE_DEVICES="${gpu}"
suffix="${MED_EVAL_SUFFIX:-0}"
util="${MED_EVAL_GPU_UTILIZATION:-0.5}"

exec python3 question_evaluate/evaluate_med.py \
  --model "${model_name}" \
  --suffix "${suffix}" \
  --save_name "${save_name}" \
  --gpu_utilization "${util}"
