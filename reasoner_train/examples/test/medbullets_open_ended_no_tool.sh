#!/usr/bin/env bash
# MedBullets（mkieffer/Medbullets）open-ended 评测：长答 + LLM judge 对齐 MCQ 选项，不启动任何 tool server（--no_kg_tool）。
# 环境：与 README 对齐见 scripts/include_agent0_readme_env.sh

: "${PYTHON_BIN:=python}"

set -euo pipefail
export PYTHONUNBUFFERED=1

MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3-8B-Base}"
EXPERIMENT_NAME=""
OUT_BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/outputs/evaluation_medbullets_open_no_tool"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"

while [[ $# -gt 0 ]]; do
  case $1 in
    --model_dir)       MODEL_DIR="$2"; shift 2 ;;
    --experiment_name) EXPERIMENT_NAME="$2"; shift 2 ;;
    --out_base_dir)    OUT_BASE_DIR="$2"; shift 2 ;;
    --gpu_ids)         GPU_IDS="$2"; shift 2 ;;
    --tensor_parallel) TENSOR_PARALLEL="$2"; shift 2 ;;
    --gpu_mem_util)    GPU_MEM_UTIL="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ -z "$EXPERIMENT_NAME" ]]; then
  echo "Error: --experiment_name is required"
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
OUT_DIR="${OUT_BASE_DIR}/${EXPERIMENT_NAME}"
mkdir -p "${OUT_DIR}"

REASONER_TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REASONER_TRAIN_ROOT
if [[ -f "${REASONER_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REASONER_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh"
fi

EVAL_SCRIPT="${REASONER_TRAIN_ROOT}/examples/test/eval_mcq_with_tools.py"
export PYTHONPATH="${REASONER_TRAIN_ROOT}:${PYTHONPATH:-}"

COMMON_ARGS=(
  --model_dir "${MODEL_DIR}"
  --no_kg_tool
  --batch_size 2
  --max_turns 0
  --max_model_len 8192
  --tensor_parallel_size "${TENSOR_PARALLEL}"
  --gpu_memory_utilization "${GPU_MEM_UTIL}"
)

echo "[medbullets_open_ended_no_tool] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} TP=${TENSOR_PARALLEL}"
echo "[medbullets_open_ended_no_tool] OUT_DIR=${OUT_DIR}"

"${PYTHON_BIN}" "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task medbullets_op4_test \
  --split op4_test \
  --out_jsonl "${OUT_DIR}/medbullets_op4_test_open_no_tool.jsonl"

"${PYTHON_BIN}" "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task medbullets_op5_test \
  --split op5_test \
  --out_jsonl "${OUT_DIR}/medbullets_op5_test_open_no_tool.jsonl"

echo "✅ Done: ${OUT_DIR}"
