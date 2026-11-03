#!/usr/bin/env bash
# Qwen3-4B-Base：依次运行 (1) MedBrowseComp（Tavily，无 kg_search）(2) MedBullets open-ended + judge（--no_kg_tool）。
# 默认 2 张卡：GPU 6,7，TP=2；可用环境变量覆盖。

: "${PYTHON_BIN:=python}"
: "${MODEL_DIR:=Qwen/Qwen3-4B-Base}"
: "${GPU_IDS:=6,7}"
: "${TENSOR_PARALLEL:=2}"
: "${GPU_MEM_UTIL:=0.85}"
: "${MEDBROWSE_SPLIT:=MedBrowseComp_50}"

set -euo pipefail
export PYTHONUNBUFFERED=1

RUN_ID="${RUN_ID:-qwen3_4b_tp${TENSOR_PARALLEL}_$(date +%Y%m%d_%H%M%S)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export GPU_IDS TENSOR_PARALLEL GPU_MEM_UTIL MODEL_DIR PYTHON_BIN

echo "=========================================="
echo "[med_eval_4b_bundle] RUN_ID=${RUN_ID}"
echo "[med_eval_4b_bundle] MODEL_DIR=${MODEL_DIR} GPU_IDS=${GPU_IDS} TP=${TENSOR_PARALLEL}"
echo "=========================================="

bash "${SCRIPT_DIR}/medbrowsecomp_test_with_tools.sh" \
  --experiment_name "${RUN_ID}_medbrowsecomp" \
  --model_dir "${MODEL_DIR}" \
  --gpu_ids "${GPU_IDS}" \
  --tensor_parallel "${TENSOR_PARALLEL}" \
  --gpu_mem_util "${GPU_MEM_UTIL}" \
  --split "${MEDBROWSE_SPLIT}"

bash "${SCRIPT_DIR}/medbullets_open_ended_no_tool.sh" \
  --experiment_name "${RUN_ID}_medbullets_open" \
  --model_dir "${MODEL_DIR}" \
  --gpu_ids "${GPU_IDS}" \
  --tensor_parallel "${TENSOR_PARALLEL}" \
  --gpu_mem_util "${GPU_MEM_UTIL}"

echo "✅ Bundle done RUN_ID=${RUN_ID}"
