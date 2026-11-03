#!/usr/bin/env bash
# MedBrowseComp（https://huggingface.co/datasets/AIM-Harvard/MedBrowseComp）
# 依赖：与 med_test_with_tools.sh 相同（vLLM、verl_tool、可选 Tavily、KG CSV）
# Python：默认使用含 vLLM 的 conda 环境（可用 PYTHON_BIN 覆盖）
# 环境变量与 Agent0/README.md（executor / Medical 环境要点）对齐，由 include_agent0_readme_env.sh 加载。
: "${PYTHON_BIN:=python}"

set -euo pipefail
export PYTHONUNBUFFERED=1

MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3-4B-Base}"
EXPERIMENT_NAME=""
OUT_BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/outputs/evaluation_medbrowsecomp"
TOOL_SERVER_URL="${TOOL_SERVER_URL:-}"
# 默认用空闲卡；vLLM 只占用 CUDA_VISIBLE_DEVICES 中前 TENSOR_PARALLEL 张（逻辑 0..TP-1）。
GPU_IDS="${GPU_IDS:-2,3,4,6,7}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-2}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.72}"
# MedBrowseComp_50 | MedBrowseComp_605 | MedBrowseComp_CUA
SPLIT="${MEDBROWSECOMP_SPLIT:-MedBrowseComp_50}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --model_dir)        MODEL_DIR="$2"; shift 2 ;;
        --experiment_name)  EXPERIMENT_NAME="$2"; shift 2 ;;
        --out_base_dir)     OUT_BASE_DIR="$2"; shift 2 ;;
        --gpu_ids)          GPU_IDS="$2"; shift 2 ;;
        --tensor_parallel)   TENSOR_PARALLEL="$2"; shift 2 ;;
        --gpu_mem_util)      GPU_MEM_UTIL="$2"; shift 2 ;;
        --split)            SPLIT="$2"; shift 2 ;;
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

EXECUTOR_TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AGENT0_ROOT="$(cd "${EXECUTOR_TRAIN_ROOT}/.." && pwd)"
export EXECUTOR_TRAIN_ROOT
if [[ -f "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh"
fi

EVAL_SCRIPT="${EXECUTOR_TRAIN_ROOT}/examples/test/eval_medbrowsecomp_with_tools.py"

COMMON_ARGS=(
  --model_dir "${MODEL_DIR}"
  --split "${SPLIT}"
  --batch_size 1
  --tool_workers 8
  --tool_types "${EVAL_TOOL_TYPES:-tavily_search}"
  --max_turns 8
  --max_new_tokens 2048
  --max_model_len 16384
  --max_obs_length 256
  --tensor_parallel_size "${TENSOR_PARALLEL}"
  --gpu_memory_utilization "${GPU_MEM_UTIL}"
  --force_tool_use
)

TAVILY_KEY_FILE="${TAVILY_API_KEY_FILE:-}"
if [[ -n "${TAVILY_KEY_FILE}" && -f "${TAVILY_KEY_FILE}" ]]; then
  COMMON_ARGS+=(--tavily_api_key_file "${TAVILY_KEY_FILE}")
fi

if [[ -f "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh"
fi

if [[ -n "${TOOL_SERVER_URL}" ]]; then
  COMMON_ARGS+=(--tool_server_url "${TOOL_SERVER_URL}")
fi

echo "[medbrowsecomp_test_with_tools] SPLIT=${SPLIT} CUDA=${GPU_IDS} TP=${TENSOR_PARALLEL} OUT=${OUT_DIR}"

"${PYTHON_BIN}" "${EVAL_SCRIPT}" \
  "${COMMON_ARGS[@]}" \
  --out_jsonl "${OUT_DIR}/medbrowsecomp_${SPLIT}.jsonl"

echo "✅ MedBrowseComp evaluation done: ${OUT_DIR}/medbrowsecomp_${SPLIT}.jsonl"
