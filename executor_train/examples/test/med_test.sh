#!/usr/bin/env bash

# 跳过询问，自动使用本地微调 checkpoint

EXECUTOR_TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AGENT0_ROOT="$(cd "${EXECUTOR_TRAIN_ROOT}/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-${AGENT0_ROOT}/artifacts/executor/agent0_executor_agent_training_med/global_step_101/actor/huggingface}"
EVAL_SCRIPT="${EXECUTOR_TRAIN_ROOT}/examples/test/eval_mcq_suite.py"
OUT_DIR="${OUT_DIR:-${EXECUTOR_TRAIN_ROOT}/outputs/evaluation}"

mkdir -p "${OUT_DIR}"

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task mmlu_pro_health \
  --split test \
  --out_jsonl "${OUT_DIR}/mmlu_pro_health_agent0_executor_med.jsonl" \
  --batch_size 4

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task mmlu_pro_biology \
  --split test \
  --out_jsonl "${OUT_DIR}/mmlu_pro_biology_agent0_executor_med.jsonl" \
  --batch_size 4

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task medqa_gbaker \
  --split test \
  --out_jsonl "${OUT_DIR}/medqa_gbaker_agent0_executor_med.jsonl" \
  --batch_size 4

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task pubmedqa_pqa_labeled \
  --split train \
  --out_jsonl "${OUT_DIR}/pubmedqa_pqa_labeled_agent0_executor_med.jsonl" \
  --batch_size 4

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task medxpertqa_text \
  --split test \
  --out_jsonl "${OUT_DIR}/medxpertqa_text_agent0_executor_med.jsonl" \
  --batch_size 4

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task medmcqa_openlifescienceai \
  --split validation \
  --out_jsonl "${OUT_DIR}/medmcqa_openlifescienceai_agent0_executor_med.jsonl" \
  --batch_size 4

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task medbullets_op4_test \
  --split op4_test \
  --out_jsonl "${OUT_DIR}/medbullets_op4_test_agent0_executor_med.jsonl" \
  --batch_size 4

python "${EVAL_SCRIPT}" \
  --model_dir "${MODEL_DIR}" \
  --yes \
  --task medbullets_op5_test \
  --split op5_test \
  --out_jsonl "${OUT_DIR}/medbullets_op5_test_agent0_executor_med.jsonl" \
  --batch_size 4
