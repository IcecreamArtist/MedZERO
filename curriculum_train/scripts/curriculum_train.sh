#!/bin/bash
set -euo pipefail

project_name="${AGENT0_CURRICULUM_PROJECT:-agent0}"

_CSCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_agent0_curriculum_memory_overrides.sh
source "${_CSCRIPT_DIR}/lib_agent0_curriculum_memory_overrides.sh"
# shellcheck source=lib_agent0_kill_math_vllm.sh
source "${_CSCRIPT_DIR}/lib_agent0_kill_math_vllm.sh"

executor_agent_path=$1
curriculum_agent_path=$2
save_path=$3
echo "save_path: $save_path"
RUN_ID=$(date +%s%N)
export RUN_ID
export NCCL_CUMEM_ENABLE=0 # 设为0减少cudagraph+allreduce的显存开销
# vLLM(v1) CuMem 与 expandable_segments:True 不兼容，会 AssertionError 后直接崩；见 vllm/device_allocator/cumem.py
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"

echo "RUN_ID=$RUN_ID"

if [[ -z "${STORAGE_PATH:-}" ]]; then
  export STORAGE_PATH="${STORAGE_PATH:-${AGENT0_ARTIFACT_ROOT:-${MEDZERO_ROOT}/artifacts}/data}"
fi
export AGENT0_CURRICULUM_MODELS_DIR="${AGENT0_CURRICULUM_MODELS_DIR:-${STORAGE_PATH}/models}"

# 与同机 Med 错开端口；须 export 供 Ray 内 curriculum_reward 使用
export AGENT0_MATH_VLLM_PORT0="${AGENT0_MATH_VLLM_PORT0:-5020}"
export AGENT0_MATH_VLLM_PORT1="${AGENT0_MATH_VLLM_PORT1:-5021}"
export AGENT0_CURRICULUM_TOOL_BASE_PORT="${AGENT0_CURRICULUM_TOOL_BASE_PORT:-${AGENT0_MATH_VLLM_PORT0}}"

# vLLM server
bash vllm_service_init/start.sh $executor_agent_path $RUN_ID
agent0_export_curriculum_tool_ports_from_run_id
echo "vLLM services started with RUN_ID=$RUN_ID"

echo "Start training curriculum: $curriculum_agent_path -> $save_path"

_TRAIN_GPUS="${AGENT0_TRAIN_GPUS:-${AGENT0_GPUS:-0,1}}"
echo "Using AGENT0_TRAIN_GPUS (curriculum verl): ${_TRAIN_GPUS}"
CUDA_VISIBLE_DEVICES=${_TRAIN_GPUS} python3 -m verl.trainer.main \
    config=examples/our_config.yaml \
    data.max_prompt_length="${AGENT0_CURR_MAX_PROMPT_LENGTH}" \
    data.max_response_length="${AGENT0_CURR_MAX_RESPONSE_LENGTH}" \
    data.rollout_batch_size="${AGENT0_CURR_ROLLOUT_BATCH_SIZE}" \
    data.val_batch_size="${AGENT0_CURR_VAL_BATCH_SIZE}" \
    worker.rollout.max_num_batched_tokens="${AGENT0_CURR_MAX_NUM_BATCHED_TOKENS}" \
    worker.rollout.gpu_memory_utilization="${AGENT0_CURR_ROLLOUT_GPU_MEM_UTIL}" \
    worker.actor.micro_batch_size_per_device_for_experience="${AGENT0_CURR_MICRO_EXP}" \
    worker.actor.micro_batch_size_per_device_for_update="${AGENT0_CURR_MICRO_UPDATE}" \
    worker.critic.global_batch_size="${AGENT0_CURR_CRITIC_GLOBAL_BATCH_SIZE}" \
    worker.critic.micro_batch_size_per_device_for_update="${AGENT0_CURR_CRITIC_MICRO_UPDATE}" \
    worker.critic.micro_batch_size_per_device_for_experience="${AGENT0_CURR_CRITIC_MICRO_EXP}" \
    worker.actor.model.model_path=$curriculum_agent_path \
    trainer.experiment_name=$save_path \
    trainer.save_checkpoint_path=${AGENT0_CURRICULUM_MODELS_DIR}/$save_path \
    trainer.total_epochs=1000 \
    worker.reward.reward_function=./examples/reward_function/curriculum_reward.py:compute_score \
    trainer.val_freq=-1 \
    trainer.n_gpus_per_node=2 \
    data.format_prompt=./examples/format_prompt/questioner.jinja \
    worker.rollout.n=2 \
    worker.actor.global_batch_size=2 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$project_name \
    trainer.max_steps=6 \
    trainer.save_freq=1

sleep 5

echo "merging model"
MERGE_STEP_FILE="${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}/latest_global_step.txt"
MERGE_STEP=""
if [[ -f "${MERGE_STEP_FILE}" ]]; then
  MERGE_STEP="$(tr -d '[:space:]' < "${MERGE_STEP_FILE}" || true)"
fi
if [[ -z "${MERGE_STEP}" ]]; then
  MERGE_STEP="$(find "${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}" -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | \
    sed -E 's#.*/global_step_([0-9]+)$#\1#' | sort -n | tail -1 || true)"
fi
if [[ -z "${MERGE_STEP}" ]] || [[ ! "${MERGE_STEP}" =~ ^[0-9]+$ ]]; then
  echo "❌ Cannot resolve merge step under ${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}"
  exit 1
fi
MERGE_LOCAL_DIR="${AGENT0_CURRICULUM_MODELS_DIR}/${save_path}/global_step_${MERGE_STEP}/actor"
if [[ ! -d "${MERGE_LOCAL_DIR}" ]]; then
  echo "❌ Merge source missing: ${MERGE_LOCAL_DIR}"
  exit 1
fi
echo "Merging from global_step_${MERGE_STEP}"
python scripts/model_merger.py --local_dir "${MERGE_LOCAL_DIR}"

sleep 10

agent0_kill_math_vllm_servers

echo "curriculum agent training finished"
