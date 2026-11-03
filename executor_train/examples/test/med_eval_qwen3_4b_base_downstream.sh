#!/usr/bin/env bash
# Qwen3-4B-Base：与 med_test.sh 相同的下游 MCQ 套件（eval_mcq_suite.py，无工具）。
# 默认使用 1～2 张 GPU（CUDA_VISIBLE_DEVICES）；4B 用 2 卡可加快 device_map 推理。

: "${PYTHON_BIN:=python}"
: "${GPU_IDS:=6,7}"

set -euo pipefail
export PYTHONUNBUFFERED=1

MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3-4B-Base}"
BATCH_SIZE="${BATCH_SIZE:-4}"
RUN_TAG="${RUN_TAG:-qwen3_4b_base_med_downstream_$(date +%Y%m%d_%H%M%S)}"

EXECUTOR_TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EXECUTOR_TRAIN_ROOT
if [[ -f "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh"
fi

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
OUT_DIR="${EXECUTOR_TRAIN_ROOT}/outputs/evaluation/${RUN_TAG}"
mkdir -p "${OUT_DIR}"

EVAL_SCRIPT="${EXECUTOR_TRAIN_ROOT}/examples/test/eval_mcq_suite.py"
export PYTHONPATH="${EXECUTOR_TRAIN_ROOT}:${PYTHONPATH:-}"

echo "[med_eval_qwen3_4b] MODEL_DIR=${MODEL_DIR} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[med_eval_qwen3_4b] OUT_DIR=${OUT_DIR}"

run_one() {
  local task="$1"
  local split="$2"
  local out_name="$3"
  echo "========== ${task} split=${split} =========="
  "${PYTHON_BIN}" "${EVAL_SCRIPT}" \
    --model_dir "${MODEL_DIR}" \
    --yes \
    --task "${task}" \
    --split "${split}" \
    --out_jsonl "${OUT_DIR}/${out_name}.jsonl" \
    --batch_size "${BATCH_SIZE}"
}

run_one mmlu_pro_health test mmlu_pro_health
run_one mmlu_pro_biology test mmlu_pro_biology
run_one medqa_gbaker test medqa_gbaker
run_one pubmedqa_pqa_labeled train pubmedqa_pqa_labeled
run_one medxpertqa_text test medxpertqa_text
run_one medmcqa_openlifescienceai validation medmcqa_openlifescienceai
run_one medbullets_op4_test op4_test medbullets_op4_test
run_one medbullets_op5_test op5_test medbullets_op5_test

echo "✅ Qwen3-4B-Base downstream MCQ suite done: ${OUT_DIR}"
