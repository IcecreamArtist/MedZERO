#!/usr/bin/env bash
# Single-GPU / single-process medical question generation (no parallel vLLM on two cards).
#
# Usage:
#   bash curriculum_train/scripts/question_generate_med_single_gpu.sh \
#     <curriculum_hf_path> <num_samples> <save_name> <cuda_device_id>
#
# Example:
#   export STORAGE_PATH="${MEDZERO_ROOT}/artifacts/data"
#   bash curriculum_train/scripts/question_generate_med_single_gpu.sh \
#     Qwen/Qwen3-4B-Base 400 my_day_run 1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

model_name="${1:?curriculum hf path}"
num_samples="${2:?num_samples}"
save_name="${3:?save_name}"
gpu="${4:?cuda device id (e.g. 1)}"

: "${STORAGE_PATH:?export STORAGE_PATH (e.g. .../Agent0_ckpts/data)}"

export CUDA_VISIBLE_DEVICES="${gpu}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"

mem="${MED_GEN_GPU_MEMORY_UTILIZATION:-0.5}"
suffix="${MED_GEN_SUFFIX:-0}"

exec python3 -m question_generate.question_generate_med \
  --model "${model_name}" \
  --suffix "${suffix}" \
  --num_samples "${num_samples}" \
  --save_name "${save_name}" \
  --gpu_memory_utilization "${mem}"
