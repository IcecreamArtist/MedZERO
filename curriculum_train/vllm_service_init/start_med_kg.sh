#!/bin/bash
set -euo pipefail

# Start medical KG + Web-search executor vLLM servers for curriculum training.
#
# Usage:
#   bash vllm_service_init/start_med_kg.sh <model_path> <run_id> [gpu_ids] [base_port] [gpu_mem_util] [max_model_len] [max_turns] [max_tokens]
# - model_path: HF / local path of the executor agent model (e.g. Qwen3-4B-Instruct)
# - run_id:     arbitrary identifier used only for log file names
# - gpu_ids:    optional, comma-separated GPU ids, default "0,1"
# - base_port:  optional, base port for vLLM servers, default 5000
# - gpu_mem_util: optional, vLLM gpu_memory_utilization, default 0.2
# - max_model_len: optional, vLLM max_model_len, default 6144
# - max_turns: optional, max tool turns per question, default 2
# - max_tokens: optional, max tokens per turn, default 128

model_path=${1:?model_path is required}
run_id=${2:?run_id is required}
gpu_ids=${3:-"0,1"}
base_port=${4:-5000}
gpu_mem_util=${5:-0.2}
max_model_len=${6:-6144}
max_turns=${7:-2}
max_tokens=${8:-128}

IFS=',' read -r gpu0 gpu1 <<< "${gpu_ids}"

export VLLM_DISABLE_COMPILE_CACHE=1

echo "[start_med_kg] model_path=${model_path}"
echo "[start_med_kg] run_id=${run_id}"
echo "[start_med_kg] gpu_ids=${gpu_ids} (gpu0=${gpu0}, gpu1=${gpu1})"
echo "[start_med_kg] base_port=${base_port} (ports: ${base_port}, $((base_port + 1)))"
echo "[start_med_kg] gpu_mem_util=${gpu_mem_util}, max_model_len=${max_model_len}, max_turns=${max_turns}, max_tokens=${max_tokens}"

AGENT0_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ -f "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh"
fi
if [[ -n "${KG_FAISS_DIR:-}" ]]; then
  echo "[start_med_kg] KG FAISS: enabled (KG_FAISS_DIR=${KG_FAISS_DIR})"
else
  echo "[start_med_kg] KG FAISS: disabled (CSV lexical fallback)"
fi

# Prefer pinned curriculum/executor python; bare `python` can resolve to the wrong env.
PY_BIN="${AGENT0_RESOLVED_PYTHON:-${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}}"
PY_BIN="${PY_BIN:-python}"
echo "[start_med_kg] PY_BIN=${PY_BIN}"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL 2>/dev/null || true

env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  CUDA_VISIBLE_DEVICES="${gpu0}" setsid "${PY_BIN}" vllm_service_init/start_vllm_server_med_kg.py \
  --port "${base_port}" \
  --model_path "${model_path}" \
  --gpu_mem_util "${gpu_mem_util}" \
  --max_model_len "${max_model_len}" \
  --max_turns "${max_turns}" \
  --max_tokens "${max_tokens}" \
  > "/tmp/vllm_medkg_${base_port}_${run_id}.log" 2>&1 &
VLLM_PID_0=$!
echo "[start_med_kg] vLLM med-kg (port ${base_port}) started, PID: ${VLLM_PID_0}"

env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  CUDA_VISIBLE_DEVICES="${gpu1}" setsid "${PY_BIN}" vllm_service_init/start_vllm_server_med_kg.py \
  --port "$((base_port + 1))" \
  --model_path "${model_path}" \
  --gpu_mem_util "${gpu_mem_util}" \
  --max_model_len "${max_model_len}" \
  --max_turns "${max_turns}" \
  --max_tokens "${max_tokens}" \
  > "/tmp/vllm_medkg_$((base_port + 1))_${run_id}.log" 2>&1 &
VLLM_PID_1=$!
echo "[start_med_kg] vLLM med-kg (port $((base_port + 1))) started, PID: ${VLLM_PID_1}"

# Give servers a moment to warm up
sleep 2

# Write PIDs to a file so the caller can kill precisely by RUN_ID.
# setsid makes each process a new session+group leader, so PGID == PID.
# The caller should use `kill -- -PID` to kill the entire process group.
PID_FILE="/tmp/vllm_pids_${run_id}.txt"
printf '%s\n' "${VLLM_PID_0}" "${VLLM_PID_1}" > "${PID_FILE}"
echo "[start_med_kg] PIDs written to ${PID_FILE} (${VLLM_PID_0}, ${VLLM_PID_1})"