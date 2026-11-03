#!/usr/bin/env bash
# =============================================================================
# reasoner_train_med.sh
# =============================================================================

set -euo pipefail
set -x

# Avoid verl Worker ValueError when Slurm sets both ROCR_* and CUDA_VISIBLE_DEVICES.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES 2>/dev/null || true

server_pid=""
cleanup() {
    if [[ -n "${server_pid:-}" ]]; then
        pkill -P -9 "$server_pid" || true
        kill -9 "$server_pid" || true
    fi
}

# 退出时仅清理本子进程树；绝不 ray stop（同机并行 Med/Agent0 等多套训练会共享 Ray）。
cleanup_ray() {
    if [[ "${EXEC_CLEANUP_RAY:-1}" == "0" ]]; then
        return 0
    fi

    # Kill descendant processes of this script only.
    local root_pid="$$"
    local pids=("$root_pid")
    local all=()
    local cur
    while ((${#pids[@]})); do
        cur="${pids[0]}"
        pids=("${pids[@]:1}")
        all+=("$cur")
        # Collect direct children of cur
        while IFS= read -r child; do
            child="${child//[[:space:]]/}"
            [[ -z "${child}" ]] && continue
            pids+=("$child")
        done < <(ps -o pid= --ppid "$cur" 2>/dev/null || true)
    done

    # Kill in reverse order (children first)
    local i
    for ((i=${#all[@]}-1; i>=0; i--)); do
        [[ "${all[i]}" == "$root_pid" ]] && continue
        kill -TERM "${all[i]}" 2>/dev/null || true
    done
    sleep 1
    for ((i=${#all[@]}-1; i>=0; i--)); do
        [[ "${all[i]}" == "$root_pid" ]] && continue
        kill -KILL "${all[i]}" 2>/dev/null || true
    done
}

cleanup_all() {
    cleanup || true
    cleanup_ray || true
}

trap cleanup_all EXIT INT TERM

###############################################################################
# Repo roots（val 默认需早于参数解析；--val_data 可覆盖）
###############################################################################

REASONER_TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
AGENT0_ROOT="$(cd "${REASONER_TRAIN_ROOT}/.." && pwd)"

###############################################################################
# 参数解析
###############################################################################

ITERATION=""
MODEL_NAME=""
TRAIN_DATA=""
TOTAL_EPOCHS="${EXEC_TOTAL_EPOCHS:-3}"
SEED="${MEDZERO_SEED:-1}"

# 默认用仓库内 MedXpert val（与 dataloader 一致）。NAS 副本曾含空 problem。
# 设 MED_REASONER_VAL_STRICT_REPO=0 可改用 MED_REASONER_VAL_DATA。
_REPO_MEDXPERT_VAL="${AGENT0_ROOT}/data/medxpert/MedXpertQA_Text_test_processed.parquet"
if [[ "${MED_REASONER_VAL_STRICT_REPO:-1}" != "0" ]] && [[ -f "${_REPO_MEDXPERT_VAL}" ]]; then
    VAL_DATA="${_REPO_MEDXPERT_VAL}"
else
    VAL_DATA="${MED_REASONER_VAL_DATA:-${_REPO_MEDXPERT_VAL}}"
fi
BASE_RUN_NAME="agent0_reasoner_agent_training_med"
CHECKPOINT_ROOT="${REASONER_CHECKPOINT_ROOT:-${AGENT0_ROOT}/artifacts/reasoner}"
CHECKPOINT_NAME="reasoner_train_dxl_v1"
LOG_ROOT="${REASONER_LOG_ROOT:-${REASONER_TRAIN_ROOT}/outputs}"
KG_CSV_PATH="${KG_CSV_PATH:-${AGENT0_ROOT}/storage/kg/kg.csv}"
KG_EXTRA_CSV_PATH="${KG_EXTRA_CSV_PATH:-${AGENT0_ROOT}/storage/kg_generated/generated_triplets.csv}"
# ↓↓↓ 新增：GPU IDs，默认 "0,1"
GPU_IDS="0,1"

while [[ $# -gt 0 ]]; do
    case $1 in
        --iteration)        ITERATION="$2";   shift 2 ;;
        --model_name)       MODEL_NAME="$2";  shift 2 ;;
        --train_data)       TRAIN_DATA="$2";  shift 2 ;;
        --val_data)         VAL_DATA="$2";    shift 2 ;;
        --base_run_name)    BASE_RUN_NAME="$2"; shift 2 ;;
        --total_epochs)     TOTAL_EPOCHS="$2"; shift 2 ;;
        --seed)             SEED="$2"; shift 2 ;;
        --checkpoint_root)  CHECKPOINT_ROOT="$2"; shift 2 ;;
        --kg_csv_path)       KG_CSV_PATH="$2";       shift 2 ;;
        --kg_extra_csv_path) KG_EXTRA_CSV_PATH="$2"; shift 2 ;;
        --checkpoint_name)  CHECKPOINT_NAME="$2"; shift 2 ;;
        # ↓↓↓ 新增：--gpu_ids 参数解析
        --gpu_ids)          GPU_IDS="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -z "$ITERATION" ]]; then
    echo "Error: --iteration is required"
    exit 1
fi
if [[ -z "$TRAIN_DATA" ]]; then
    echo "Error: --train_data is required"
    exit 1
fi

###############################################################################
# 根据 iteration 确定 model_name 和 run_name
###############################################################################

if [[ "$ITERATION" -eq 1 ]]; then
    if [[ -z "$MODEL_NAME" ]]; then
        echo "Error: --model_name is required for iteration 1 (cold start)"
        exit 1
    fi
    run_name="${BASE_RUN_NAME}_iter1"
else
    if [[ -n "$MODEL_NAME" ]]; then
        echo "Warning: --model_name is ignored for iteration ${ITERATION}, using previous checkpoint."
    fi

    prev_iter=$((ITERATION - 1))
    prev_run_name="${BASE_RUN_NAME}_iter${prev_iter}"
    prev_ckpt_dir="${CHECKPOINT_ROOT}/${CHECKPOINT_NAME}/${prev_run_name}"

    if [[ ! -d "$prev_ckpt_dir" ]]; then
        echo "Error: Previous checkpoint directory not found: ${prev_ckpt_dir}"
        echo "  Please ensure iteration $((ITERATION - 1)) training has completed."
        exit 1
    fi

    latest_step_dir=""
    if [[ -f "${prev_ckpt_dir}/latest_checkpointed_iteration.txt" ]]; then
        _exec_step="$(tr -d '[:space:]' < "${prev_ckpt_dir}/latest_checkpointed_iteration.txt")"
        if [[ -n "${_exec_step}" ]] && [[ "${_exec_step}" =~ ^[0-9]+$ ]]; then
            _cand="${prev_ckpt_dir}/global_step_${_exec_step}"
            if [[ -d "${_cand}" ]]; then
                latest_step_dir="${_cand}"
            fi
        fi
    fi
    if [[ -z "$latest_step_dir" ]]; then
        latest_step_dir=$(find "$prev_ckpt_dir" -maxdepth 1 -name "global_step_*" -type d \
            | sort -t_ -k3 -n | tail -1)
    fi

    if [[ -z "$latest_step_dir" ]]; then
        echo "Error: No global_step_* checkpoint found in ${prev_ckpt_dir}"
        exit 1
    fi

    MODEL_NAME="${latest_step_dir}/actor/huggingface"

    if [[ ! -d "$MODEL_NAME" ]]; then
        echo "Error: HuggingFace model not found at: ${MODEL_NAME}"
        exit 1
    fi

    run_name="${BASE_RUN_NAME}_iter${ITERATION}"
fi

###############################################################################
# 路径校验
###############################################################################

if [[ "$ITERATION" -gt 1 ]] && [[ ! -d "$MODEL_NAME" ]]; then
    echo "Error: Model path does not exist: ${MODEL_NAME}"
    exit 1
fi

if [[ ! -f "$TRAIN_DATA" ]]; then
    echo "Error: Training data does not exist: ${TRAIN_DATA}"
    exit 1
fi

echo "===== Reasoner Training (medical) - Iteration ${ITERATION} ====="
echo "Model      : ${MODEL_NAME}"
echo "Train data : ${TRAIN_DATA}"
echo "Val data   : ${VAL_DATA}"
echo "Run name   : ${run_name}"
echo "TotalEpochs: ${TOTAL_EPOCHS}"
echo "Seed       : ${SEED}"
# ↓↓↓ 新增：打印 GPU 配置
echo "GPU IDs    : ${GPU_IDS}"

###############################################################################
# 超参配置
###############################################################################

rl_alg=adpo
# 与 CUDA_VISIBLE_DEVICES（由 GPU_IDS 导出）中可见卡数一致；单卡时须为 1，否则 Ray/VERL 易异常。
IFS=',' read -ra _EXEC_GPU_ARR <<< "${GPU_IDS// /}"
n_gpus_per_node="${EXEC_N_GPUS_PER_NODE:-${#_EXEC_GPU_ARR[@]}}"
n_nodes=1
## Stable-first defaults (can be overridden by env vars)
n="${EXEC_ROLLOUT_N:-4}"
batch_size="${EXEC_TRAIN_BATCH_SIZE:-64}"
ppo_mini_batch_size="${EXEC_PPO_MINI_BATCH_SIZE:-64}"
max_prompt_length=1024
max_response_length="${EXEC_MAX_RESPONSE_LENGTH:-2048}"
max_obs_length=512
temperature=1.0
top_p=1.0
enable_agent=True
strategy="fsdp"
# 与 EXEC_TOOL_TYPES 对齐：仅 kg 时可 export EXEC_ACTION_STOP_TOKENS='</kg_search>'
action_stop_tokens="${EXEC_ACTION_STOP_TOKENS:-</search>,</kg_search>,</tavily_search>}"
max_turns="${EXEC_AGENT_MAX_TURNS:-2}"
kl_loss_coef=1e-2
kl_coef=1e-2
entropy_coeff=0
kl_loss_type=low_var_kl
lr=1e-6
reward_manager=torl_mc_answer
ppo_micro_batch_size_per_gpu=1
log_prob_micro_batch_size_per_gpu="${EXEC_LOGPROB_MICRO_BSZ:-4}"
tensor_model_parallel_size=1
gpu_memory_utilization="${EXEC_GPU_MEMORY_UTILIZATION:-0.35}"
do_offload=True
use_dynamic_bsz=False
ulysses_sequence_parallel_size=1
fsdp_size=-1
additional_eos_token_ids=[151645]
mask_observations=True
enable_mtrl=False
max_action_length=2048
rollout_mode='async'
val_batch_size="${EXEC_VAL_BATCH_SIZE:-256}"
max_num_seqs="${EXEC_ROLLOUT_MAX_NUM_SEQS:-256}"
tool_call_timeout="${EXEC_TOOL_CALL_TIMEOUT:-120}"
tool_call_max_retries="${EXEC_TOOL_CALL_MAX_RETRIES:-8}"
# Stability knobs (override via env): CUDA illegal-access / val OOM mitigations.
enforce_eager="${EXEC_ENFORCE_EAGER:-False}"
val_before_train="${EXEC_VAL_BEFORE_TRAIN:-True}"
test_freq="${EXEC_TEST_FREQ:-10}"
save_freq="${EXEC_SAVE_FREQ:-20}"
nccl_debug="${EXEC_NCCL_DEBUG:-WARN}"
# 注册顺序影响「单条 action 同时被多种工具解析」时的优先级（少见）。
# 默认仅 kg_search；需要网页检索时 export EXEC_TOOL_TYPES=tavily_search,kg_search（与 MedAgent0_pipeline2 等一致）。
tool_types="${EXEC_TOOL_TYPES:-kg_search}"
workers_per_tool="${EXEC_TOOL_WORKERS_PER_TOOL:-16}"

###############################################################################
# 环境变量
###############################################################################

if [[ -f "${REASONER_TRAIN_ROOT}/scripts/include_wandb_api_key_from_file.sh" ]]; then
  # shellcheck source=/dev/null
  source "${REASONER_TRAIN_ROOT}/scripts/include_wandb_api_key_from_file.sh"
fi

# Resolve conda（与 MedAgent0_pipeline2.run_with_conda 一致）
if ! command -v conda &> /dev/null; then
    if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
        # shellcheck source=/dev/null
        source "${HOME}/anaconda3/etc/profile.d/conda.sh"
    elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
        # shellcheck source=/dev/null
        source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    elif [[ -f "/opt/conda/etc/profile.d/conda.sh" ]]; then
        # shellcheck source=/dev/null
        source "/opt/conda/etc/profile.d/conda.sh"
    fi
else
    eval "$(conda shell.bash hook 2>/dev/null)" || true
fi

export VERL_RUN_ID=$run_name
export MEDZERO_SEED="${SEED}"
export PYTHONHASHSEED="${SEED}"
export NCCL_DEBUG="${nccl_debug}"
export VLLM_USE_V1=1
# Reduce CUDA graph / allocator races that show up as illegal memory access.
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export KG_CSV_PATH="$KG_CSV_PATH"
export KG_EXTRA_CSV_PATH="$KG_EXTRA_CSV_PATH"
export PYTHONPATH="${REASONER_TRAIN_ROOT}:${REASONER_TRAIN_ROOT}/verl${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -f "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh"
fi
# ↓↓↓ 新增：将 GPU_IDS 设置为 CUDA_VISIBLE_DEVICES，控制训练进程可见的 GPU
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

# verl rank0 的 TCPStore：单机勿用调度器注入的 10.x（Ray worker 不继承 shell 时由 ray/base.py 再注入 MY_HOST_IP）。
if [[ "${REASONER_MULTINODE:-0}" == "1" ]]; then
    export MY_HOST_IP="${MY_HOST_IP:-${REASONER_DIST_MASTER_ADDR:-127.0.0.1}}"
else
    export MY_HOST_IP="${REASONER_DIST_MASTER_ADDR:-127.0.0.1}"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
fi

EXEC_PYTHON="${REASONER_PYTHON_BIN:-${AGENT0_RESOLVED_PYTHON:-}}"
if [[ -z "${EXEC_PYTHON}" ]]; then
    EXEC_PYTHON="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
fi
if [[ -z "${EXEC_PYTHON}" ]]; then
    echo "ERROR: cannot resolve python (set REASONER_PYTHON_BIN or run via MedAgent0_pipeline2 run_with_conda)." >&2
    exit 1
fi

###############################################################################
# Tool Server 启动
###############################################################################

action_stop_tokens_file="$(pwd)$(mktemp)"
mkdir -p "$(dirname "$action_stop_tokens_file")"
echo -e -n "$action_stop_tokens" | tee "$action_stop_tokens_file"
echo "action_stop_tokens_file=${action_stop_tokens_file}"

# NOTE:
# Ray worker processes sometimes cannot reach the first IP returned by `hostname -i`.
# For single-node runs, always connect via loopback to avoid timeouts.
tool_server_bind_host="${TOOL_SERVER_BIND_HOST:-0.0.0.0}"     # server listen
tool_server_connect_host="${TOOL_SERVER_CONNECT_HOST:-127.0.0.1}"  # client connect
port=$(shuf -i 30000-31000 -n 1)
tool_server_url="http://${tool_server_connect_host}:${port}/get_observation"
mkdir -p "${LOG_ROOT}"
TOOL_SERVER_LOG="${LOG_ROOT}/tool_server_${ITERATION}_$(date +'%Y%m%d_%H%M%S').log"

"${EXEC_PYTHON}" -m verl_tool.servers.serve \
    --host "$tool_server_bind_host" --port "$port" \
    --tool_type "$tool_types" \
    --workers_per_tool "$workers_per_tool" \
    > "${TOOL_SERVER_LOG}" 2>&1 &
server_pid=$!
echo "Tool server (pid=${server_pid}) started at ${tool_server_url}"
echo "Tool server log: ${TOOL_SERVER_LOG}"
sleep 2
if ! kill -0 "${server_pid}" 2>/dev/null; then
    echo "ERROR: tool server failed to start; tail log:" >&2
    sed -n '1,80p' "${TOOL_SERVER_LOG}" >&2 || true
    exit 1
fi

###############################################################################
# 日志目录
###############################################################################

TIMESTAMP_DIR="$(date +'%Y-%m-%d/%H-%M-%S')"
LOG_DIR="${LOG_ROOT}/${TIMESTAMP_DIR}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/main_ppo_search.log"
echo "Logging to ${LOG_FILE}"

###############################################################################
# 训练
###############################################################################

_EXEC_RAY_OPT=()
if [[ -n "${EXEC_RAY_NUM_CPUS:-}" ]]; then
    _EXEC_RAY_OPT=(ray_init.num_cpus="${EXEC_RAY_NUM_CPUS}")
fi

PYTHONUNBUFFERED=1 "${EXEC_PYTHON}" -m verl_tool.trainer.main_ppo_search \
    algorithm.adv_estimator=$rl_alg \
    +actor_rollout_ref.actor.policy_loss_fn=$rl_alg \
    +algorithm.min_score_for_scaling=0.3 \
    +algorithm.max_score_for_scaling=0.8 \
    +algorithm.min_advantage_scale=0.6 \
    +actor_rollout_ref.actor.max_epsilon_bonus=0.1 \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$batch_size \
    +data.seed=$SEED \
    data.val_batch_size=$val_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.truncation='right' \
    reward_model.reward_manager=$reward_manager \
    reward_model.launch_reward_fn_async=True \
    actor_rollout_ref.model.path=$MODEL_NAME \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model'] \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    +actor_rollout_ref.actor.data_loader_seed=$SEED \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.strategy=$strategy \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.kl_loss_type=$kl_loss_type \
    actor_rollout_ref.actor.entropy_coeff=$entropy_coeff \
    actor_rollout_ref.actor.fsdp_config.param_offload=$do_offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$do_offload \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=$fsdp_size \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    actor_rollout_ref.agent.enable_agent=$enable_agent \
    actor_rollout_ref.agent.tool_server_url=$tool_server_url \
    actor_rollout_ref.agent.max_prompt_length=$max_prompt_length \
    actor_rollout_ref.agent.max_response_length=$max_response_length \
    actor_rollout_ref.agent.max_start_length=$max_prompt_length \
    actor_rollout_ref.agent.max_obs_length=$max_obs_length \
    actor_rollout_ref.agent.max_turns=$max_turns \
    +actor_rollout_ref.agent.tool_call_time_out=$tool_call_timeout \
    +actor_rollout_ref.agent.tool_call_max_retries=$tool_call_max_retries \
    actor_rollout_ref.agent.additional_eos_token_ids=$additional_eos_token_ids \
    actor_rollout_ref.agent.mask_observations=$mask_observations \
    actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file \
    actor_rollout_ref.agent.enable_mtrl=$enable_mtrl \
    actor_rollout_ref.agent.max_action_length=$max_action_length \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$tensor_model_parallel_size \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.enforce_eager=$enforce_eager \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.temperature=$temperature \
    actor_rollout_ref.rollout.top_p=$top_p \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.n=$n \
    +actor_rollout_ref.rollout.seed=$SEED \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.rollout.max_num_seqs=$max_num_seqs \
    actor_rollout_ref.rollout.mode=$rollout_mode \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.ref.fsdp_config.param_offload=$do_offload \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    critic.optim.lr=1e-5 \
    critic.strategy=$strategy \
    critic.model.path=$MODEL_NAME \
    critic.model.fsdp_config.fsdp_size=$fsdp_size \
    critic.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    critic.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$CHECKPOINT_NAME \
    trainer.experiment_name=$run_name \
    trainer.val_before_train=$val_before_train \
    trainer.default_hdfs_dir=null \
    trainer.default_local_dir="${CHECKPOINT_ROOT}/${CHECKPOINT_NAME}/${run_name}" \
    trainer.n_gpus_per_node=$n_gpus_per_node \
    trainer.nnodes=$n_nodes \
    +trainer.remove_previous_ckpt_in_save=True \
    trainer.save_freq=$save_freq \
    trainer.test_freq=$test_freq \
    trainer.total_epochs=$TOTAL_EPOCHS \
    +trainer.rollout_data_dir="${CHECKPOINT_ROOT}/${CHECKPOINT_NAME}/${run_name}/rollout_logs" \
    "${_EXEC_RAY_OPT[@]}" \
    2>&1 | tee "${LOG_FILE}"

# actor_rollout_ref.rollout.max_num_seqs=256
###############################################################################
# 清理
###############################################################################

cleanup

echo "✅ Reasoner training iter${ITERATION} (medical) finished"