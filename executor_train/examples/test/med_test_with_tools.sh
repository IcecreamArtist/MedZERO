#!/usr/bin/env bash
# Reasoner evaluation with Web and/or KG tools. See scripts/include_agent0_readme_env.sh.

set -euo pipefail

###############################################################################
# 参数解析
###############################################################################

EXECUTOR_TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AGENT0_ROOT="$(cd "${EXECUTOR_TRAIN_ROOT}/.." && pwd)"
MODEL_DIR="Qwen/Qwen3-4B-Base"
JUDGE_MODEL="Qwen/Qwen3-4B-Base"
EXPERIMENT_NAME=""
OUT_BASE_DIR="${EXECUTOR_TRAIN_ROOT}/outputs/evaluation_tools"
TOOL_SERVER_URL="${TOOL_SERVER_URL:-}"
# ↓↓↓ 新增：GPU IDs，默认 "1"（与原脚本保持一致）
GPU_IDS="1"

while [[ $# -gt 0 ]]; do
    case $1 in
        --model_dir)        MODEL_DIR="$2";        shift 2 ;;
        --judge_model)      JUDGE_MODEL="$2";      shift 2 ;;
        --experiment_name)  EXPERIMENT_NAME="$2";  shift 2 ;;
        --out_base_dir)     OUT_BASE_DIR="$2";     shift 2 ;;
        # ↓↓↓ 新增：--gpu_ids 参数解析
        --gpu_ids)          GPU_IDS="$2";          shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -z "$EXPERIMENT_NAME" ]]; then
    echo "Error: --experiment_name is required"
    exit 1
fi

if [[ ! -d "$MODEL_DIR" ]] && [[ "$MODEL_DIR" != *"/"* || "$MODEL_DIR" == "Qwen/"* ]]; then
    :
elif [[ ! -d "$MODEL_DIR" ]]; then
    echo "Error: Model directory does not exist: ${MODEL_DIR}"
    exit 1
fi

###############################################################################
# 输出目录：以 experiment_name 作为子目录
###############################################################################

OUT_DIR="${OUT_BASE_DIR}/${EXPERIMENT_NAME}"
mkdir -p "${OUT_DIR}"

###############################################################################
# GPU 配置
###############################################################################

# ↓↓↓ 修改：改为使用 --gpu_ids 参数，不再依赖环境变量fallback
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
echo "[med_test_with_tools] Using GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[med_test_with_tools] Experiment  : ${EXPERIMENT_NAME}"
echo "[med_test_with_tools] Model dir   : ${MODEL_DIR}"
echo "[med_test_with_tools] Output dir  : ${OUT_DIR}"

###############################################################################
# 公共参数
###############################################################################

EVAL_SCRIPT="${EXECUTOR_TRAIN_ROOT}/examples/test/eval_mcq_with_tools.py"

COMMON_ARGS=(
  --model_dir "${MODEL_DIR}"
  --judge_model "${JUDGE_MODEL}"
  --batch_size 2
  --tool_workers 8
  --tool_types "${EVAL_TOOL_TYPES:-kg_search}"
  --max_turns 4
  --max_obs_length 256
)

export EXECUTOR_TRAIN_ROOT
if [[ -f "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh"
fi

# Pass a Tavily key file only when the caller set TAVILY_API_KEY_FILE.
TAVILY_KEY_FILE="${TAVILY_API_KEY_FILE:-}"
_TOOL_TYPES_NOW="${EVAL_TOOL_TYPES:-kg_search}"
if [[ "${_TOOL_TYPES_NOW}" == *tavily* && -n "${TAVILY_KEY_FILE}" && -f "${TAVILY_KEY_FILE}" ]]; then
  COMMON_ARGS+=(--tavily_api_key_file "${TAVILY_KEY_FILE}")
fi
unset _TOOL_TYPES_NOW

AGENT0_ROOT="$(cd "${EXECUTOR_TRAIN_ROOT}/.." && pwd)"
if [[ -f "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh"
fi

if [ -n "${TOOL_SERVER_URL}" ]; then
  COMMON_ARGS+=(--tool_server_url "${TOOL_SERVER_URL}")
  echo "[med_test_with_tools] Using external tool server: ${TOOL_SERVER_URL}"
else
  echo "[med_test_with_tools] No TOOL_SERVER_URL set; will auto-start a new tool server for each task"
fi

###############################################################################
# 评测各任务，jsonl 文件统一放在 OUT_DIR 下
###############################################################################

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task mmlu_pro_health \
  --split test \
  --out_jsonl "${OUT_DIR}/mmlu_pro_health.jsonl"

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task mmlu_pro_biology \
  --split test \
  --out_jsonl "${OUT_DIR}/mmlu_pro_biology.jsonl"

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task medqa_gbaker \
  --split test \
  --out_jsonl "${OUT_DIR}/medqa_gbaker.jsonl"

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task pubmedqa_pqa_labeled \
  --split train \
  --out_jsonl "${OUT_DIR}/pubmedqa_pqa_labeled.jsonl"

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task medxpertqa_text \
  --split test \
  --out_jsonl "${OUT_DIR}/medxpertqa_text.jsonl"

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task medmcqa_openlifescienceai \
  --split validation \
  --out_jsonl "${OUT_DIR}/medmcqa_openlifescienceai.jsonl"

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task medbullets_op4_test \
  --split op4_test \
  --out_jsonl "${OUT_DIR}/medbullets_op4_test.jsonl"

python "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --task medbullets_op5_test \
  --split op5_test \
  --out_jsonl "${OUT_DIR}/medbullets_op5_test.jsonl"

# MedBrowseComp（多跳浏览基准，HF: AIM-Harvard/MedBrowseComp）：
#   bash executor_train/examples/test/medbrowsecomp_test_with_tools.sh \
#     --experiment_name YOUR_RUN --model_dir ... [--split MedBrowseComp_50]

echo "✅ Evaluation finished. Results saved to: ${OUT_DIR}"