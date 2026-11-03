#!/bin/bash
set -euo pipefail

project_name=agent0_med_curriculum_v1
VLLM_CLEANED_UP=0

###############################################################################
# 1) Parse arguments
###############################################################################

ITERATION=""
EXPERIMENT_NAME=""
INIT_EXECUTOR_MODEL=""
INIT_CURRICULUM_MODEL=""
EXECUTOR_RUN_NAME=""
EXECUTOR_CHECKPOINT_ROOT=""
GPU_IDS="0,1"
# Optional: GPUs for med-kg reward vLLM only. When empty, defaults to GPU_IDS (may OOM with 8B + training on same cards).
VLLM_GPU_IDS=""
VLLM_BASE_PORT=5000
VLLM_SERVERS="5000,5001"
TOTAL_EPOCHS=1000
# When trainer.max_steps is set (this script uses 6), total_epochs must be 1.
# Otherwise fit() keeps iterating empty epochs after the step budget and often
# Partial FSDP checkpoints are skipped when a later iteration loads the Reasoner.
MAX_STEPS=6
SEED="${MEDZERO_SEED:-1}"
# Resume verl trainer from .../global_step_N (FSDP actor + dataloader). Empty = train from scratch.
RESUME_FROM_GLOBAL_STEP=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iteration)        ITERATION="$2";             shift 2 ;;
    --experiment_name)  EXPERIMENT_NAME="$2";       shift 2 ;;
    --executor_model)   INIT_EXECUTOR_MODEL="$2";   shift 2 ;;
    --curriculum_model) INIT_CURRICULUM_MODEL="$2"; shift 2 ;;
    --executor_run_name)      EXECUTOR_RUN_NAME="$2";        shift 2 ;;
    --executor_checkpoint_root) EXECUTOR_CHECKPOINT_ROOT="$2"; shift 2 ;;
    --gpu_ids)          GPU_IDS="$2";               shift 2 ;;
    --vllm_gpu_ids)     VLLM_GPU_IDS="$2";          shift 2 ;;
    --vllm_base_port)   VLLM_BASE_PORT="$2";        shift 2 ;;
    --vllm_servers)     VLLM_SERVERS="$2";         shift 2 ;;
    --total_epochs)     TOTAL_EPOCHS="$2";          shift 2 ;;
    --max_steps)        MAX_STEPS="$2";             shift 2 ;;
    --seed)             SEED="$2";                  shift 2 ;;
    --resume_from_global_step) RESUME_FROM_GLOBAL_STEP="$2"; shift 2 ;;
    *) echo "❌ Unknown argument: $1"; exit 1 ;;
  esac
done

if [[ "${MAX_STEPS}" -gt 0 && "${TOTAL_EPOCHS}" -ne 1 ]]; then
  echo "⚠️  max_steps=${MAX_STEPS} requires total_epochs=1 (was ${TOTAL_EPOCHS}); overriding."
  TOTAL_EPOCHS=1
fi

if [[ -z "${ITERATION}" ]]; then
  echo "❌ --iteration is required"
  exit 1
fi
export MEDZERO_SEED="${SEED}"
export PYTHONHASHSEED="${SEED}"
if [[ -z "${EXPERIMENT_NAME}" ]]; then
  echo "❌ --experiment_name is required"
  exit 1
fi
if ! [[ "${ITERATION}" =~ ^[1-9][0-9]*$ ]]; then
  echo "❌ --iteration must be a positive integer, got: '${ITERATION}'"
  exit 1
fi
if [[ "${ITERATION}" -eq 1 ]]; then
  if [[ -z "${INIT_EXECUTOR_MODEL}" ]]; then
    echo "❌ --executor_model is required when --iteration 1"
    exit 1
  fi
  if [[ -z "${INIT_CURRICULUM_MODEL}" ]]; then
    echo "❌ --curriculum_model is required when --iteration 1"
    exit 1
  fi
fi

if [[ ! "${VLLM_SERVERS}" =~ ^[0-9]+,[0-9]+$ ]]; then
  echo "❌ --vllm_servers must be PORT0,PORT1, got: '${VLLM_SERVERS}'"
  exit 1
fi
IFS=',' read -r VLLM_PORT_0 VLLM_PORT_1 <<< "${VLLM_SERVERS}"
if (( VLLM_PORT_1 != VLLM_PORT_0 + 1 )); then
  echo "❌ --vllm_servers currently requires consecutive ports, got: '${VLLM_SERVERS}'"
  exit 1
fi
VLLM_BASE_PORT="${VLLM_PORT_0}"

_AGENT0_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ -f "${_AGENT0_ROOT}/scripts/include_medzero_paths.sh" ]]; then
  # shellcheck source=/dev/null
  source "${_AGENT0_ROOT}/scripts/include_medzero_paths.sh"
else
  export MEDZERO_ROOT="${_AGENT0_ROOT}"
  export AGENT0_ROOT="${_AGENT0_ROOT}"
  export AGENT0_ARTIFACT_ROOT="${AGENT0_ARTIFACT_ROOT:-${_AGENT0_ROOT}/artifacts}"
  export AGENT0_EXECUTOR_CKPT_BASE="${AGENT0_EXECUTOR_CKPT_BASE:-${AGENT0_ARTIFACT_ROOT}/executor}"
  export AGENT0_CURRICULUM_MODELS_DIR="${AGENT0_CURRICULUM_MODELS_DIR:-${AGENT0_ARTIFACT_ROOT}/curriculum/models}"
  export STORAGE_PATH="${STORAGE_PATH:-${AGENT0_ARTIFACT_ROOT}/data}"
fi
unset _AGENT0_ROOT

if [[ "${ITERATION}" -ge 2 ]]; then
  if [[ -z "${EXECUTOR_RUN_NAME}" ]]; then
    echo "❌ --executor_run_name is required when --iteration >= 2"
    exit 1
  fi
  if [[ -z "${EXECUTOR_CHECKPOINT_ROOT}" ]]; then
    EXECUTOR_CHECKPOINT_ROOT="${AGENT0_EXECUTOR_CKPT_BASE:-${AGENT0_ARTIFACT_ROOT:-${MEDZERO_ROOT}/artifacts}/executor}"
    echo "⚠️  --executor_checkpoint_root not set, using default: ${EXECUTOR_CHECKPOINT_ROOT}"
  fi
fi

###############################################################################
# 2) Environment & paths
###############################################################################

if [[ -z "${STORAGE_PATH:-}" ]]; then
  export STORAGE_PATH="${AGENT0_ARTIFACT_ROOT:-${MEDZERO_ROOT}/artifacts}/data"
  echo "⚠️  STORAGE_PATH not set, using default: ${STORAGE_PATH}"
else
  echo "✅ STORAGE_PATH: ${STORAGE_PATH}"
fi
export AGENT0_CURRICULUM_MODELS_DIR="${AGENT0_CURRICULUM_MODELS_DIR:-${STORAGE_PATH}/models}"

cleanup_vllm() {
  # 仅按 RUN_ID 杀本脚本启动的 med vLLM（见 start_med_kg.sh 写的 /tmp/vllm_pids_*）。
  # 不做按端口 ss 扫描，避免同机其他任务占用相同端口时被误杀；不用 ray stop / pkill python。
  if [[ "${VLLM_CLEANED_UP:-0}" -eq 1 ]]; then
    return 0
  fi
  VLLM_CLEANED_UP=1
  local _lib
  _lib="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib_med_curriculum_kill_vllm.sh"
  # shellcheck source=lib_med_curriculum_kill_vllm.sh
  source "${_lib}"
  med_curriculum_kill_vllm_servers
  echo "  ✅ vLLM cleanup (PID file for RUN_ID=${RUN_ID})."
}

###############################################################################
# Helper functions
###############################################################################

is_valid_hf_ckpt_dir() {
  local hf_dir="$1"
  [[ -d "${hf_dir}" ]] || return 1
  [[ -f "${hf_dir}/config.json" ]] || return 1

  if [[ -f "${hf_dir}/model.safetensors" ]] || [[ -f "${hf_dir}/pytorch_model.bin" ]]; then
    return 0
  fi

  python - "${hf_dir}" <<'PY'
import json, os, re, sys, glob
hf_dir = sys.argv[1]
def fail():
  sys.exit(1)

idx = os.path.join(hf_dir, "model.safetensors.index.json")
if os.path.exists(idx):
  try:
    j = json.load(open(idx, "r"))
  except Exception:
    fail()
  wm = j.get("weight_map", {})
  if not wm:
    fail()
  needed = set(wm.values())
  for fn in needed:
    if not os.path.exists(os.path.join(hf_dir, fn)):
      fail()
  if not any(fn.endswith(".safetensors") for fn in needed):
    fail()
  sys.exit(0)

shards = sorted(glob.glob(os.path.join(hf_dir, "model-*-of-*.safetensors")))
if not shards:
  fail()
m = re.search(r"model-(\d+)-of-(\d+)\.safetensors$", os.path.basename(shards[-1]))
if not m:
  fail()
total = int(m.group(2))
present = set()
for p in shards:
  mm = re.search(r"model-(\d+)-of-(\d+)\.safetensors$", os.path.basename(p))
  if not mm:
    fail()
  if int(mm.group(2)) != total:
    fail()
  present.add(int(mm.group(1)))
if present != set(range(1, total + 1)):
  fail()
sys.exit(0)
PY
}

resolve_prev_curriculum_ckpt() {
  local prev_iter_dir="$1"
  local latest_file="${prev_iter_dir}/latest_global_step.txt"
  [[ -f "${latest_file}" ]] || return 1

  local latest_step step hf_dir
  latest_step="$(tr -d '[:space:]' < "${latest_file}")"
  [[ -n "${latest_step}" ]] || return 1
  [[ "${latest_step}" =~ ^[0-9]+$ ]] || return 1

  # 从 latest 步开始尝试（与 latest_global_step.txt 一致），再向下回退；
  # 避免「最新步已写完、但前一步目录残缺」时永远匹配不到有效 ckpt。
  for ((step=latest_step; step>=0; step--)); do
    hf_dir="${prev_iter_dir}/global_step_${step}/actor/huggingface"
    if is_valid_hf_ckpt_dir "${hf_dir}"; then
      echo "${hf_dir}"
      return 0
    fi
  done

  return 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CURR_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${CURR_ROOT}"
echo "cwd: $(pwd)"

###############################################################################
# 3) Resolve checkpoint paths
###############################################################################

echo "===== Resolving checkpoint paths for iteration ${ITERATION} ====="

save_path="${EXPERIMENT_NAME}_iter${ITERATION}"

if [[ "${ITERATION}" -eq 1 ]]; then
  curriculum_agent_path="${INIT_CURRICULUM_MODEL}"
  executor_agent_path="${INIT_EXECUTOR_MODEL}"

  echo "✅ Using provided curriculum model : ${curriculum_agent_path}"
  echo "✅ Using provided executor model   : ${executor_agent_path}"

else
  PREV_ITER=$(( ITERATION - 1 ))

  PREV_CURR_DIR="${AGENT0_CURRICULUM_MODELS_DIR}/${EXPERIMENT_NAME}_iter${PREV_ITER}"
  PREV_CURR_LATEST_FILE="${PREV_CURR_DIR}/latest_global_step.txt"

  if [[ ! -f "${PREV_CURR_LATEST_FILE}" ]]; then
    echo "❌ Cannot find: ${PREV_CURR_LATEST_FILE}"
    echo "   Make sure iteration-${PREV_ITER} curriculum training has finished."
    exit 1
  fi

  PREV_CURR_STEP="$(tr -d '[:space:]' < "${PREV_CURR_LATEST_FILE}")"
  if [[ -z "${PREV_CURR_STEP}" ]]; then
    echo "❌ latest_global_step.txt is empty: ${PREV_CURR_LATEST_FILE}"
    exit 1
  fi

  curriculum_agent_path="$(resolve_prev_curriculum_ckpt "${PREV_CURR_DIR}" || true)"
  if [[ -z "${curriculum_agent_path}" ]]; then
    echo "❌ Cannot find a valid curriculum HF checkpoint under: ${PREV_CURR_DIR}"
    echo "   latest_global_step.txt=${PREV_CURR_STEP} (newest may be incomplete)."
    exit 1
  fi

  echo "✅ Loaded iter-${PREV_ITER} curriculum from (fallback-safe): ${curriculum_agent_path}"

  prev_exec_iter=${PREV_ITER}
  prev_exec_run_name="${EXECUTOR_RUN_NAME}_iter${prev_exec_iter}"

  EXEC_PREV_DIR="${EXECUTOR_CHECKPOINT_ROOT}/${EXECUTOR_RUN_NAME}/${prev_exec_run_name}"

  if [[ ! -d "${EXEC_PREV_DIR}" ]]; then
    echo "❌ Executor checkpoint directory not found: ${EXEC_PREV_DIR}"
    echo "   Make sure executor training for iteration-${prev_exec_iter} has finished."
    exit 1
  fi

  EXEC_LATEST_STEP_DIR=""
  EXEC_LATEST_FILE="${EXEC_PREV_DIR}/latest_checkpointed_iteration.txt"
  if [[ -f "${EXEC_LATEST_FILE}" ]]; then
    exec_step_num="$(tr -d '[:space:]' < "${EXEC_LATEST_FILE}")"
    if [[ -n "${exec_step_num}" ]] && [[ "${exec_step_num}" =~ ^[0-9]+$ ]]; then
      _exec_cand="${EXEC_PREV_DIR}/global_step_${exec_step_num}"
      if [[ -d "${_exec_cand}" ]]; then
        EXEC_LATEST_STEP_DIR="${_exec_cand}"
      fi
    fi
  fi
  if [[ -z "${EXEC_LATEST_STEP_DIR}" ]]; then
    EXEC_LATEST_STEP_DIR=$(find "${EXEC_PREV_DIR}" -maxdepth 1 -name "global_step_*" -type d \
      | sort -t_ -k3 -n | tail -1)
  fi

  if [[ -z "${EXEC_LATEST_STEP_DIR}" ]]; then
    echo "❌ No global_step_* checkpoint found in: ${EXEC_PREV_DIR}"
    exit 1
  fi

  executor_agent_path="${EXEC_LATEST_STEP_DIR}/actor/huggingface"
  if [[ ! -d "${executor_agent_path}" ]]; then
    echo "❌ Executor HF model directory not found: ${executor_agent_path}"
    exit 1
  fi
  if [[ ! -f "${executor_agent_path}/config.json" ]]; then
    echo "❌ config.json not found in: ${executor_agent_path}"
    exit 1
  fi

  echo "✅ Loaded executor from previous iter-${prev_exec_iter}: ${executor_agent_path}"
fi

echo "--------------------------------------------------------------------"
echo "  iteration          : ${ITERATION}"
echo "  experiment_name    : ${EXPERIMENT_NAME}"
echo "  curriculum_agent   : ${curriculum_agent_path}"
echo "  executor_agent     : ${executor_agent_path}"
echo "  save_path          : ${save_path}"
echo "  gpu_ids            : ${GPU_IDS}"
echo "  vllm_gpu_ids       : ${VLLM_GPU_IDS:-${GPU_IDS}} (med-kg vLLM; default=same as gpu_ids)"
echo "  vllm_servers       : ${VLLM_SERVERS}"
echo "  vllm_base_port     : ${VLLM_BASE_PORT}"
echo "  total_epochs       : ${TOTAL_EPOCHS}"
echo "--------------------------------------------------------------------"

###############################################################################
# 4) Runtime environment variables
###############################################################################

RUN_ID=$(date +%s%N)
export RUN_ID
trap 'cleanup_vllm' EXIT INT TERM

export NCCL_CUMEM_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export NO_PROXY="0.0.0.0,127.0.0.1,localhost"
export VLLM_SERVERS
export VLLM_BASE_PORT
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.2}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-6144}"
VLLM_REWARD_MAX_TURNS="${VLLM_REWARD_MAX_TURNS:-2}"
VLLM_REWARD_MAX_TOKENS="${VLLM_REWARD_MAX_TOKENS:-128}"

echo "RUN_ID=${RUN_ID}"

###############################################################################
# 5) Start vLLM executor servers
###############################################################################

MED_KG_GPU_IDS="${VLLM_GPU_IDS:-${GPU_IDS}}"
echo "Starting vLLM med-kg services for iteration ${ITERATION}..."
bash vllm_service_init/start_med_kg.sh \
  "${executor_agent_path}" \
  "${RUN_ID}" \
  "${MED_KG_GPU_IDS}" \
  "${VLLM_BASE_PORT}" \
  "${VLLM_GPU_MEM_UTIL}" \
  "${VLLM_MAX_MODEL_LEN}" \
  "${VLLM_REWARD_MAX_TURNS}" \
  "${VLLM_REWARD_MAX_TOKENS}"
echo "vLLM med-kg services started with RUN_ID=${RUN_ID}"

wait_vllm_tcp_port() {
  local port="$1"
  local deadline=$((SECONDS + ${VLLM_STARTUP_WAIT_SEC:-900}))
  echo "Waiting for vLLM to listen on port ${port} (timeout ${VLLM_STARTUP_WAIT_SEC:-900}s)..."
  while (( SECONDS < deadline )); do
    if timeout 1 bash -c "echo >/dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
      echo "✅ Port ${port} is open"
      return 0
    fi
    sleep 5
  done
  echo "❌ Timed out waiting for port ${port}"
  return 1
}
wait_vllm_tcp_port "${VLLM_PORT_0}" || exit 1
wait_vllm_tcp_port "${VLLM_PORT_1}" || exit 1

###############################################################################
# 6) Run curriculum training
###############################################################################

echo "Start training curriculum (iteration ${ITERATION}): ${curriculum_agent_path} -> ${save_path}"

LOAD_CKPT_ARG=()
if [[ -n "${RESUME_FROM_GLOBAL_STEP}" ]]; then
  _CKPT_ROOT="${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}/global_step_${RESUME_FROM_GLOBAL_STEP}"
  if [[ ! -d "${_CKPT_ROOT}/actor" ]]; then
    echo "❌ --resume_from_global_step: missing FSDP checkpoint: ${_CKPT_ROOT}/actor"
    exit 1
  fi
  _CKPT_ABS="$(cd "$(dirname "${_CKPT_ROOT}")" && pwd)/$(basename "${_CKPT_ROOT}")"
  echo "▶ Resuming verl from ${_CKPT_ABS}"
  LOAD_CKPT_ARG=(trainer.load_checkpoint_path="${_CKPT_ABS}")
fi

# ↓↓↓ 修改：将硬编码的 0,1 替换为 ${GPU_IDS}
# 正式版本
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python3 -m verl.trainer.main \
#   config=examples/our_config.yaml \
#   data.max_response_length=2048 \
#   worker.actor.model.model_path="${curriculum_agent_path}" \
#   trainer.experiment_name="${save_path}" \
#   trainer.save_checkpoint_path="${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}" \
#   trainer.total_epochs="${TOTAL_EPOCHS}" \
#   worker.reward.reward_function=./examples/reward_function/curriculum_med_reward.py:compute_score \
#   trainer.val_freq=-1 \
#   trainer.n_gpus_per_node=2 \
#   data.format_prompt=./examples/format_prompt/questioner_med.jinja \
#   worker.rollout.n=4 \
#   worker.rollout.max_num_batched_tokens=32768 \
#   worker.actor.global_batch_size=128 \
#   "trainer.logger=['console','wandb']" \
#   trainer.project_name="${project_name}" \
#   trainer.max_steps=6 \
#   trainer.save_freq=1

# 从第一测试版本的修改：
# 添加了: worker.rollout.max_num_batched_tokens=32768
# data.max_response_length=96
# worker.rollout.n=2
# worker.actor.global_batch_size=2

# 第二测试版本：
# 显存：略降 batch / 预填 token，且满足 rollout_batch_size(512) 与 (512*n) 对 micro 的整除约束。
# global_batch_size 16→8：512%8=0；rollout n=2 → 1024 仍能被 micro_batch_size_per_device_for_experience(8) 整除。
# 可通过环境变量覆盖（MedAgent0_pipeline / run_med_pipeline_memory_tuned.sh 会 export）：
#   MED_CURR_GLOBAL_BATCH_SIZE, MED_CURR_MAX_NUM_BATCHED_TOKENS, MED_CURR_MAX_RESPONSE_LENGTH,
#   MED_CURR_ROLLOUT_N（并行生成路数，越小越省显存/越不易压垮奖励侧 vLLM）
_CURR_GBS="${MED_CURR_GLOBAL_BATCH_SIZE:-8}"
_CURR_MBT="${MED_CURR_MAX_NUM_BATCHED_TOKENS:-6144}"
_CURR_MRL="${MED_CURR_MAX_RESPONSE_LENGTH:-512}"
_CURR_ROLL_N="${MED_CURR_ROLLOUT_N:-2}"
IFS=',' read -r -a _CURR_TRAIN_GPU_ARR <<< "${GPU_IDS// /}"
_CURR_NGPU="${#_CURR_TRAIN_GPU_ARR[@]}"
if [[ "${_CURR_NGPU}" -lt 1 ]]; then
  echo "❌ Invalid --gpu_ids: '${GPU_IDS}'"
  exit 1
fi
echo "Curriculum verl: n_gpus_per_node=${_CURR_NGPU} (from --gpu_ids), worker.rollout.n=${_CURR_ROLL_N}, total_epochs=${TOTAL_EPOCHS}, max_steps=${MAX_STEPS}"
# verl 若以非零退出，set -e 会直接结束脚本，导致后面的 FSDP→HF merge 永远不会执行（日志里看不到「Merging model」）。
set +e
CUDA_VISIBLE_DEVICES="${GPU_IDS}" python3 -m verl.trainer.main \
  config=examples/our_config.yaml \
  data.max_response_length="${_CURR_MRL}" \
  data.seed="${SEED}" \
  worker.rollout.seed="${SEED}" \
  worker.actor.model.model_path="${curriculum_agent_path}" \
  trainer.experiment_name="${save_path}" \
  trainer.save_checkpoint_path="${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}" \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  worker.reward.reward_function=./examples/reward_function/curriculum_med_reward.py:compute_score \
  trainer.val_freq=-1 \
  trainer.n_gpus_per_node="${_CURR_NGPU}" \
  data.format_prompt=./examples/format_prompt/questioner_med.jinja \
  worker.rollout.n="${_CURR_ROLL_N}" \
  worker.rollout.max_num_batched_tokens="${_CURR_MBT}" \
  worker.actor.global_batch_size="${_CURR_GBS}" \
  "trainer.logger=['console','wandb']" \
  trainer.project_name="${project_name}" \
  trainer.max_steps="${MAX_STEPS}" \
  trainer.save_freq=1 \
  trainer.save_limit=1 \
  "${LOAD_CKPT_ARG[@]}"
_CURR_VERL_EC=$?
set -e
if [[ "${_CURR_VERL_EC}" -ne 0 ]]; then
  echo "⚠️  verl trainer exited with code ${_CURR_VERL_EC}; still running FSDP→HF merge if checkpoints exist."
fi

# 第三测试版本：
# CUDA_VISIBLE_DEVICES="${GPU_IDS}" python3 -m verl.trainer.main \
#   config=examples/our_config.yaml \
#   data.max_response_length=1024 \
#   worker.actor.model.model_path="${curriculum_agent_path}" \
#   trainer.experiment_name="${save_path}" \
#   trainer.save_checkpoint_path="${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}" \
#   trainer.total_epochs="${TOTAL_EPOCHS}" \
#   worker.reward.reward_function=./examples/reward_function/curriculum_med_reward.py:compute_score \
#   trainer.val_freq=-1 \
#   trainer.n_gpus_per_node=2 \
#   data.format_prompt=./examples/format_prompt/questioner_med.jinja \
#   worker.rollout.n=3 \
#   worker.rollout.max_num_batched_tokens=8192 \
#   worker.actor.global_batch_size=16 \
#   "trainer.logger=['console','wandb']" \
#   trainer.project_name="${project_name}" \
#   trainer.max_steps=6 \
#   trainer.save_freq=1

###############################################################################
# 7) Merge checkpoint and cleanup
###############################################################################

sleep 5

echo "Merging model for iteration ${ITERATION}..."
MERGE_STEP_FILE="${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}/latest_global_step.txt"
MERGE_STEP=""
if [[ -f "${MERGE_STEP_FILE}" ]]; then
  MERGE_STEP="$(tr -d '[:space:]' < "${MERGE_STEP_FILE}")"
fi
if [[ -z "${MERGE_STEP}" ]]; then
  MERGE_STEP="$(find "${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}" -maxdepth 1 -type d -name 'global_step_*' \
    | sed -E 's#.*/global_step_([0-9]+)$#\1#' | sort -n | tail -1)"
fi
if [[ -z "${MERGE_STEP}" ]]; then
  echo "❌ Cannot resolve merge step under ${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}"
  exit 1
fi
# Prefer the newest complete FSDP shard set (non-empty optim + readable model zip).
# Warnings must go to stderr so command substitution only captures the step id.
_pick_merge_step() {
  local root="$1"
  local step=""
  local candidate
  for candidate in $(find "${root}" -maxdepth 1 -type d -name 'global_step_*' \
      | sed -E 's#.*/global_step_([0-9]+)$#\1#' | sort -nr); do
    local actor="${root}/global_step_${candidate}/actor"
    local m0="${actor}/model_world_size_2_rank_0.pt"
    local o0="${actor}/optim_world_size_2_rank_0.pt"
    if [[ -s "${m0}" && -s "${o0}" ]] && python - "${m0}" <<'PY'
import sys, zipfile
sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)
PY
    then
      step="${candidate}"
      break
    fi
    echo "⚠️  skip incomplete/corrupt global_step_${candidate}" >&2
  done
  printf '%s' "${step}"
}
_RESOLVED_MERGE="$(_pick_merge_step "${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}")"
if [[ -n "${_RESOLVED_MERGE}" ]]; then
  MERGE_STEP="${_RESOLVED_MERGE}"
fi
if ! [[ "${MERGE_STEP}" =~ ^[0-9]+$ ]]; then
  echo "❌ No complete FSDP checkpoint to merge under ${AGENT0_CURRICULUM_MODELS_DIR}/${save_path} (got '${MERGE_STEP}')"
  exit 1
fi
echo "Merging from global_step_${MERGE_STEP}"
if ! python scripts/model_merger.py \
  --local_dir "${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}/global_step_${MERGE_STEP}/actor"; then
  echo "❌ model_merger.py failed for global_step_${MERGE_STEP}"
  exit 1
fi

sleep 10

echo "Stopping vLLM servers for RUN_ID=${RUN_ID}..."
cleanup_vllm

if [[ "${_CURR_VERL_EC}" -ne 0 ]]; then
  echo "⚠️  Curriculum script finished: verl had exit ${_CURR_VERL_EC}, but merge succeeded."
fi
echo "✅ Curriculum training (iteration ${ITERATION}) finished."
echo "   Saved to: ${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}"