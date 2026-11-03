#!/usr/bin/env bash

###############################################################################
# MedZERO training pipeline. Examiner Agent proposes tasks; Reasoner Agent solves them.
#
# Stages: Examiner training → data curation → Reasoner training (ADPO + tools) → optional evaluation
#
# 额外能力：
#   --preset              一键套用 README「Ablation Studies」中的常见组合
#   --executor_tools      Reasoner 工具列表（默认 tavily_search,kg_search）
#   --eval_tools          终评 eval_mcq 的 --tool_types（默认同 executor_tools）
#   --executor_kg_mode    both | extra_only | base_only（检索用 KG 来源消融）
#   --isolate_kg_to_experiment  按实验名隔离三元组目录（两类三元组**不要混用**）：
#       - **Examiner training**：整次训练共写一个 tmp CSV（reward 门槛内才 append）：
#         …/kg_generated/<EXPERIMENT>/curriculum_tmp/generated_triplets.csv
#         These temporary triplets are not the Reasoner's extra KG.
#       - **Data curation / generation**（已训好的 Examiner Agent 上出题等）：单独生成、写入
#         …/kg_generated/<EXPERIMENT>/generated_triplets.csv（由 upload 等脚本在
#         `KG_DATA_CURATION_EXTRA_TRIPLETS_CSV` 指向的路径追加；见 question_evaluate/upload_med.py）。
#       - **Reasoner training**：`KG_EXTRA` / `EXEC_KG_EXTRA` **仅**指向上述 data-curation 稳定 CSV + 原始 KG_CSV_PATH。
#   --curriculum_append_triplets 0|1  Whether the Examiner appends triplets (default 1)
#   --list_presets        打印预设说明后退出（无需 --experiment_name）
#
# kg_search（verl_tool）：训练和评测子进程由 Reasoner 训练脚本与 eval 脚本 export
#   KG_CSV_PATH、KG_EXTRA_CSV_PATH；工具会在内存中合并主表与扩展表（与 README 一致）。
#   可选环境：KG_SEARCH_MODE=bm25|linear，KG_SEARCH_MAX_TRIPLES=N。
#
# 用法见仓库 README。
#
# 默认数据与 checkpoint：`scripts/include_medzero_paths.sh`（可用环境变量覆盖）。
#
###############################################################################

set -euo pipefail

_PIPELINE_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT0_ROOT="$(cd "${_PIPELINE_SCRIPTS_DIR}/.." && pwd)"
if [[ -f "${_PIPELINE_SCRIPTS_DIR}/include_medzero_paths.sh" ]]; then
    # shellcheck source=/dev/null
    source "${_PIPELINE_SCRIPTS_DIR}/include_medzero_paths.sh"
else
    export AGENT0_ARTIFACT_ROOT="${AGENT0_ARTIFACT_ROOT:-${AGENT0_ROOT}/artifacts}"
    export STORAGE_PATH="${STORAGE_PATH:-${AGENT0_ARTIFACT_ROOT}/data}"
    export AGENT0_CURRICULUM_MODELS_DIR="${AGENT0_CURRICULUM_MODELS_DIR:-${AGENT0_ARTIFACT_ROOT}/curriculum/models}"
    export AGENT0_EXECUTOR_CKPT_BASE="${AGENT0_EXECUTOR_CKPT_BASE:-${AGENT0_ARTIFACT_ROOT}/executor}"
    export EXECUTOR_CHECKPOINT_ROOT="${EXECUTOR_CHECKPOINT_ROOT:-${AGENT0_EXECUTOR_CKPT_BASE}}"
    export AGENT0_HF_CACHE_ROOT="${AGENT0_HF_CACHE_ROOT:-${AGENT0_ARTIFACT_ROOT}/huggingface}"
fi
unset _PIPELINE_SCRIPTS_DIR

ORIGINAL_ARGS=("$@")

log() { echo "[$(date +'%Y-%m-%d %H:%M:%S')] $*"; }
log_error() { echo "[$(date +'%Y-%m-%d %H:%M:%S')] ERROR: $*" >&2; }

###############################################################################
# 退出时仅清理本子进程树（绝不 ray stop，避免同机并行 Med/Agent0 等共用 Ray 时被一锅端）
###############################################################################
pipeline_cleanup_ray() {
    if [[ "${PIPELINE_CLEANUP_RAY:-1}" == "0" ]]; then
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
        while IFS= read -r child; do
            [[ -z "${child}" ]] && continue
            pids+=("$child")
        done < <(ps -o pid= --ppid "$cur" 2>/dev/null || true)
    done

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

trap pipeline_cleanup_ray EXIT INT TERM

###############################################################################
# 配置参数解析
###############################################################################

BASE_EXECUTOR_MODEL=""
BASE_CURRICULUM_MODEL=""
EXPERIMENT_NAME=""
NUM_ITERATIONS=3
NUM_SAMPLES_PER_ITER=1000
SEED="${MEDZERO_SEED:-1}"
NUM_OPTIONS="${MED_NUM_OPTIONS:-10}"
RESUME_FROM_ITER=0
RESUME_STAGE="curriculum"
ONLY_STAGE="all"
SKIP_EVALUATION=false
STORAGE_PATH="${STORAGE_PATH:-${AGENT0_ARTIFACT_ROOT:-${AGENT0_ROOT}/artifacts}/data}"
KG_CSV_PATH="${KG_CSV_PATH:-${AGENT0_ROOT}/storage/kg/kg.csv}"
KG_PATH="${KG_PATH:-${AGENT0_ROOT}/storage/kg_generated/generated_triplets.csv}"
CURRICULUM_TOTAL_EPOCHS=""
EXECUTOR_TOTAL_EPOCHS=""
CURRICULUM_CONDA_ENV="${CURRICULUM_CONDA_ENV:-medzero-curriculum}"
EXECUTOR_CONDA_ENV="${EXECUTOR_CONDA_ENV:-medzero-executor}"
# ↓↓↓ 新增：GPU ID 配置，默认使用 0,1
GPU_IDS="0,1"
# med-kg 奖励 vLLM 使用的 GPU；留空则与 GPU_IDS 相同（8B 时常与训练抢显存，建议单独指定两张卡）
VLLM_GPU_IDS=""
VLLM_SERVERS="5000,5001"
VLLM_BASE_PORT=5000

# --- Ablation switches ---
ABLATION_PRESET=""
EXECUTOR_TOOL_TYPES=""
EVAL_TOOL_TYPES=""
MED_CURRICULUM_APPEND_TRIPLETS="1"
MED_TRIPLET_ADMISSION_MODE="${MED_TRIPLET_ADMISSION_MODE:-frontier}"
MED_TRIPLET_RANDOM_SEED="${MED_TRIPLET_RANDOM_SEED:-0}"
EXECUTOR_KG_MODE="both"
ISOLATE_KG_TO_EXPERIMENT=false
LIST_PRESETS_ONLY=false
EXPLICIT_EXECUTOR_TOOLS=0
EXPLICIT_EVAL_TOOLS=0
EXPLICIT_EXECUTOR_KG_MODE=0
EXPLICIT_CURRICULUM_APPEND=0
EXPLICIT_TRIPLET_ADMISSION=0
EXPLICIT_ISOLATE_KG=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --base_reasoner_model|--base_executor_model)
            BASE_EXECUTOR_MODEL="$2"
            shift 2
            ;;
        --base_examiner_model|--base_curriculum_model)
            BASE_CURRICULUM_MODEL="$2"
            shift 2
            ;;
        --experiment_name)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        --num_iterations)
            NUM_ITERATIONS="$2"
            shift 2
            ;;
        --num_samples_per_iter)
            NUM_SAMPLES_PER_ITER="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --num_options)
            NUM_OPTIONS="$2"
            shift 2
            ;;
        --resume_from_iter)
            RESUME_FROM_ITER="$2"
            shift 2
            ;;
        --resume_stage)
            RESUME_STAGE="$2"
            shift 2
            ;;
        --only_stage)
            ONLY_STAGE="$2"
            shift 2
            ;;
        --skip_evaluation)
            SKIP_EVALUATION=true
            shift
            ;;
        --storage_path)
            STORAGE_PATH="$2"
            shift 2
            ;;
        --kg_path)
            KG_PATH="$2"
            shift 2
            ;;
        --kg_csv_path)
            KG_CSV_PATH="$2"
            shift 2
            ;;
        --curriculum_total_epochs)
            CURRICULUM_TOTAL_EPOCHS="$2"
            shift 2
            ;;
        --executor_total_epochs)
            EXECUTOR_TOTAL_EPOCHS="$2"
            shift 2
            ;;
        --curriculum_conda_env)
            CURRICULUM_CONDA_ENV="$2"
            shift 2
            ;;
        --executor_conda_env)
            EXECUTOR_CONDA_ENV="$2"
            shift 2
            ;;
        # ↓↓↓ 新增：--gpus 参数解析
        --gpus)
            GPU_IDS="$2"
            shift 2
            ;;
        --vllm_servers)
            VLLM_SERVERS="$2"
            shift 2
            ;;
        --vllm_gpu_ids)
            VLLM_GPU_IDS="$2"
            shift 2
            ;;
        --preset)
            ABLATION_PRESET="$2"
            shift 2
            ;;
        --executor_tools)
            EXECUTOR_TOOL_TYPES="$2"
            EXPLICIT_EXECUTOR_TOOLS=1
            shift 2
            ;;
        --eval_tools)
            EVAL_TOOL_TYPES="$2"
            EXPLICIT_EVAL_TOOLS=1
            shift 2
            ;;
        --executor_kg_mode)
            EXECUTOR_KG_MODE="$2"
            EXPLICIT_EXECUTOR_KG_MODE=1
            shift 2
            ;;
        --isolate_kg_to_experiment)
            ISOLATE_KG_TO_EXPERIMENT=true
            EXPLICIT_ISOLATE_KG=1
            shift
            ;;
        --curriculum_append_triplets)
            MED_CURRICULUM_APPEND_TRIPLETS="$2"
            EXPLICIT_CURRICULUM_APPEND=1
            shift 2
            ;;
        --no_curriculum_kg_append)
            MED_CURRICULUM_APPEND_TRIPLETS=0
            EXPLICIT_CURRICULUM_APPEND=1
            shift
            ;;
        --triplet_admission_mode)
            MED_TRIPLET_ADMISSION_MODE="$2"
            EXPLICIT_TRIPLET_ADMISSION=1
            shift 2
            ;;
        --triplet_random_seed)
            MED_TRIPLET_RANDOM_SEED="$2"
            shift 2
            ;;
        --list_presets)
            LIST_PRESETS_ONLY=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 --experiment_name NAME [OPTIONS]"
            exit 1
            ;;
    esac
done

if [[ "${LIST_PRESETS_ONLY}" == "true" ]]; then
    cat <<'EOF'
MedZERO presets (explicit flags override the preset):

  full | 0 | medagent0
      Full MedZERO: Examiner appends triplets, Reasoner uses Web + KG, base KG and accumulated triplets.

  med_baseline | 2
      不自动改工具或路径；用于「仅改医学 prompt / 奖励脚本」的对照——请改代码后仍用本脚本跑统一流程。

  exec_kg_only | 3
      Reasoner and final eval use kg_search only (no Web / Tavily).

  exec_kg_web | 4
      Reasoner tools are tavily_search,kg_search (Web + KG).

  no_curriculum_kg_append | 5
      Examiner does not append triplets (No persistence on the Examiner side).

  executor_extra_kg_only | 6
      Reasoner retrieval uses only accumulated triplets (extra_only) and isolates them per experiment.

  no_persistence | 7
      No persistence: Examiner tmp triplets and data-curation triplets are not kept.

  all_persist | 8
      Persist all admissible triplets.

  random_persist | 9
      Size-matched random: sample as many triplets as the frontier band would keep.

Full usage: bash scripts/medzero_pipeline.sh --experiment_name NAME
EOF
    exit 0
fi

apply_ablation_preset() {
    [[ -z "${ABLATION_PRESET}" ]] && return 0
    local p
    p="$(echo "${ABLATION_PRESET}" | tr '[:upper:]' '[:lower:]')"
    case "${p}" in
        full|0|medzero|medagent0|medagent0_full) ;;
        2|med_baseline|medical_baseline) ;;
        3|exec_kg_only)
            [[ "${EXPLICIT_EXECUTOR_TOOLS}" -eq 0 ]] && EXECUTOR_TOOL_TYPES="kg_search"
            [[ "${EXPLICIT_EVAL_TOOLS}" -eq 0 ]] && EVAL_TOOL_TYPES="kg_search"
            ;;
        4|exec_kg_web)
            [[ "${EXPLICIT_EXECUTOR_TOOLS}" -eq 0 ]] && EXECUTOR_TOOL_TYPES="tavily_search,kg_search"
            [[ "${EXPLICIT_EVAL_TOOLS}" -eq 0 ]] && EVAL_TOOL_TYPES="tavily_search,kg_search"
            ;;
        5|no_curriculum_kg_append|no_kg_append)
            [[ "${EXPLICIT_CURRICULUM_APPEND}" -eq 0 ]] && MED_CURRICULUM_APPEND_TRIPLETS=0
            ;;
        6|executor_extra_kg_only|extra_kg_only)
            [[ "${EXPLICIT_EXECUTOR_KG_MODE}" -eq 0 ]] && EXECUTOR_KG_MODE="extra_only"
            [[ "${EXPLICIT_ISOLATE_KG}" -eq 0 ]] && ISOLATE_KG_TO_EXPERIMENT=true
            ;;
        7|no_persistence)
            [[ "${EXPLICIT_CURRICULUM_APPEND}" -eq 0 ]] && MED_CURRICULUM_APPEND_TRIPLETS=0
            [[ "${EXPLICIT_TRIPLET_ADMISSION}" -eq 0 ]] && MED_TRIPLET_ADMISSION_MODE="none"
            ;;
        8|all_persist)
            [[ "${EXPLICIT_TRIPLET_ADMISSION}" -eq 0 ]] && MED_TRIPLET_ADMISSION_MODE="all"
            ;;
        9|random_persist)
            [[ "${EXPLICIT_TRIPLET_ADMISSION}" -eq 0 ]] && MED_TRIPLET_ADMISSION_MODE="random"
            ;;
        *)
            echo "Unknown --preset '${ABLATION_PRESET}'. Use --list_presets for names."
            exit 1
            ;;
    esac
}

apply_ablation_preset

case "${RESUME_STAGE}" in
    examiner) RESUME_STAGE="curriculum" ;;
    reasoner) RESUME_STAGE="executor" ;;
esac
case "${ONLY_STAGE}" in
    examiner) ONLY_STAGE="curriculum" ;;
    reasoner) ONLY_STAGE="executor" ;;
esac

BASE_EXECUTOR_MODEL="${BASE_EXECUTOR_MODEL:-Qwen/Qwen3-8B-Base}"
BASE_CURRICULUM_MODEL="${BASE_CURRICULUM_MODEL:-Qwen/Qwen3-8B-Base}"

if [[ -z "$EXPERIMENT_NAME" ]]; then
    echo "Error: Missing required arguments"
    echo ""
    echo "Usage: $0 --experiment_name NAME [--base_examiner_model MODEL] [--base_reasoner_model MODEL] [OPTIONS]"
    echo ""
    echo "Required:"
    echo "  --experiment_name:       Experiment base name (e.g., medzero_run)"
    echo "                           Derives internal run names {name}_curriculum (Examiner) and {name}_executor (Reasoner)"
    echo ""
    echo "Optional models (default: Qwen/Qwen3-8B-Base):"
    echo "  --base_examiner_model, --base_reasoner_model"
    echo ""
    echo "Optional:"
    echo "  --gpus:                  Comma-separated GPU IDs for Examiner/Reasoner training (default: 0,1)"
    echo "  --vllm_gpu_ids:          GPUs for med-kg reward vLLM only (default: same as --gpus; 8B 建议与训练错开)"
    echo "  --vllm_servers:          Comma-separated vLLM ports (default: 5000,5001)"
    echo "  --num_iterations:        Number of iterations (default: 3)"
    echo "  --num_samples_per_iter:  Number of samples per iteration (default: 1000)"
    echo "  --seed:                  Training/data seed propagated to the Examiner and the Reasoner (default: 1)"
    echo "  --num_options:           Examiner option-set size, 2-10 (default: 10)"
    echo "  --resume_from_iter:      Resume from iteration N (default: 0)"
    echo "  --resume_stage:          Resume stage: examiner|data|reasoner (default: examiner). Internal aliases: curriculum, executor"
    echo "  --only_stage:            Run one stage: all|examiner|data|reasoner (default: all)"
    echo "  --skip_evaluation:       Skip final evaluation (default: false)"
    echo "  --storage_path:          Storage path (default: <repo>/artifacts/data)"
    echo "  --kg_csv_path:           Path to immutable base medical KG CSV"
    echo "  --kg_path:               Path to accumulated triplet CSV"
    echo "  --curriculum_total_epochs: Override Examiner training total_epochs"
    echo "  --executor_total_epochs:   Override Reasoner training total_epochs"
    echo "  --curriculum_conda_env:    Conda env name for Examiner steps (default: medzero-curriculum)"
    echo "  --executor_conda_env:      Conda env name for Reasoner steps (default: medzero-executor)"
    echo ""
    echo "Persistence and tool switches (see README):"
    echo "  --preset NAME              Shortcut: full|med_baseline|exec_kg_only|exec_kg_web|no_curriculum_kg_append|executor_extra_kg_only|no_persistence|all_persist|random_persist (aliases: 0–9)"
    echo "  --triplet_admission_mode:  Data-curation persistence: frontier (Frontier band) | all (Persist all) | none (No persistence) | random (Size-matched random). Default: frontier"
    echo "  --triplet_random_seed:     Seed for random size-matched persistence (default: 0)"
    echo "  --executor_tools LIST      e.g. kg_search or tavily_search,kg_search (sets EXEC_TOOL_TYPES)"
    echo "  --eval_tools LIST          Final eval tool_types (default: same as executor_tools)"
    echo "  --executor_kg_mode MODE    both | extra_only | base_only"
        echo "  --isolate_kg_to_experiment curriculum_tmp/ (RL triplets) vs data-curation generated_triplets.csv (executor extra only); no merge between them"
    echo "  --curriculum_append_triplets 0|1   Whether the Examiner appends triplets to CSV"
    echo "  --no_curriculum_kg_append          Same as --curriculum_append_triplets 0"
    echo "  --list_presets             Print preset table and exit"
    exit 1
fi

if [[ "${RESUME_STAGE}" != "curriculum" && "${RESUME_STAGE}" != "data" && "${RESUME_STAGE}" != "executor" ]]; then
    log_error "Invalid --resume_stage '${RESUME_STAGE}'. Allowed: curriculum|data|executor"
    exit 1
fi
if [[ "${ONLY_STAGE}" != "all" && "${ONLY_STAGE}" != "curriculum" && "${ONLY_STAGE}" != "data" && "${ONLY_STAGE}" != "executor" ]]; then
    log_error "Invalid --only_stage '${ONLY_STAGE}'. Allowed: all|curriculum|data|executor"
    exit 1
fi

if [[ "${EXECUTOR_KG_MODE}" != "both" && "${EXECUTOR_KG_MODE}" != "extra_only" && "${EXECUTOR_KG_MODE}" != "base_only" ]]; then
    log_error "Invalid --executor_kg_mode '${EXECUTOR_KG_MODE}'. Allowed: both|extra_only|base_only"
    exit 1
fi

if [[ ! "${VLLM_SERVERS}" =~ ^[0-9]+,[0-9]+$ ]]; then
    log_error "Invalid --vllm_servers '${VLLM_SERVERS}'. Expected format: PORT0,PORT1 (e.g. 5000,5001)"
    exit 1
fi
IFS=',' read -r VLLM_PORT_0 VLLM_PORT_1 <<< "${VLLM_SERVERS}"
if (( VLLM_PORT_1 != VLLM_PORT_0 + 1 )); then
    log_error "Invalid --vllm_servers '${VLLM_SERVERS}'. Current pipeline requires consecutive ports (e.g. 5000,5001)."
    exit 1
fi
VLLM_BASE_PORT="${VLLM_PORT_0}"

MED_VLLM_GPUS="${VLLM_GPU_IDS:-$GPU_IDS}"

# Running only curriculum/data doesn't have executor, so final evaluation should be skipped.
if [[ "${ONLY_STAGE}" != "executor" && "${ONLY_STAGE}" != "all" ]]; then
    SKIP_EVALUATION=true
fi

###############################################################################
# 从 experiment_name 派生子实验名
###############################################################################

CURRICULUM_EXPERIMENT_NAME="${EXPERIMENT_NAME}_curriculum"
EXERCUTOR_EXPERIMENT_NAME="${EXPERIMENT_NAME}_executor"

###############################################################################
# 环境变量设置
###############################################################################

export STORAGE_PATH
export MEDZERO_SEED="${SEED}"
export PYTHONHASHSEED="${SEED}"
if ! [[ "${NUM_OPTIONS}" =~ ^([2-9]|10)$ ]]; then
    log_error "Invalid --num_options: ${NUM_OPTIONS}; expected 2-10"
    exit 1
fi
export MED_NUM_OPTIONS="${NUM_OPTIONS}"
export NCCL_CUMEM_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export MED_CURRICULUM_APPEND_TRIPLETS
case "${MED_TRIPLET_ADMISSION_MODE}" in
    frontier|all|none|random) ;;
    *)
        log_error "Invalid triplet admission mode: ${MED_TRIPLET_ADMISSION_MODE}"
        exit 1
        ;;
esac
export MED_TRIPLET_ADMISSION_MODE
export MED_TRIPLET_RANDOM_SEED

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT0_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CURRICULUM_ROOT="${AGENT0_ROOT}/curriculum_train"
EXECUTOR_ROOT="${AGENT0_ROOT}/executor_train"

export MEDZERO_ROOT="${AGENT0_ROOT}"
export HUGGINGFACENAME="${HUGGINGFACENAME:-}"
export NCCL_CUMEM_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
# Secrets come from the environment: WANDB_API_KEY, HF_TOKEN, TAVILY_API_KEY.
if [[ -n "${BRIGHTDATA_API_KEY:-}" ]]; then export BRIGHTDATA_API_KEY; fi

if [[ -f "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh" ]]; then
    # shellcheck source=/dev/null
    source "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh"
fi

EXECUTOR_CHECKPOINT_ROOT="${EXECUTOR_CHECKPOINT_ROOT:-${AGENT0_EXECUTOR_CKPT_BASE:-${AGENT0_ARTIFACT_ROOT:-${AGENT0_ROOT}/artifacts}/executor}}"
EXECUTOR_CHECKPOINT_DIR="${EXECUTOR_CHECKPOINT_ROOT}/${EXERCUTOR_EXPERIMENT_NAME}"

mkdir -p \
  "$STORAGE_PATH/evaluation" \
  "${AGENT0_CURRICULUM_MODELS_DIR:-${AGENT0_ARTIFACT_ROOT}/curriculum/models}" \
  "$STORAGE_PATH/generated_question" \
  "$STORAGE_PATH/temp_results" \
  "${AGENT0_EXECUTOR_CKPT_BASE:-${AGENT0_ARTIFACT_ROOT}/executor}" \
  "${AGENT0_HF_CACHE_ROOT:-${AGENT0_ARTIFACT_ROOT}/huggingface}"

RUN_OUTPUT_DIR="${EXECUTOR_ROOT}/outputs/evaluation_tools/${EXPERIMENT_NAME}"

# Auto log all stdout/stderr for each pipeline run.
PIPELINE_TS="$(date +%Y%m%d_%H%M%S)"
PIPELINE_LOG_DIR="${AGENT0_ROOT}/logs/full_pipeline_${PIPELINE_TS}"
PIPELINE_LOG_FILE="${PIPELINE_LOG_DIR}/pipeline.log"
mkdir -p "${PIPELINE_LOG_DIR}"
exec > >(tee -a "${PIPELINE_LOG_FILE}") 2>&1
echo "[pipeline] Log file: ${PIPELINE_LOG_FILE}"
if [[ -n "${KG_FAISS_DIR:-}" ]]; then
    echo "[pipeline] KG FAISS: enabled (KG_FAISS_DIR=${KG_FAISS_DIR})"
else
    echo "[pipeline] KG FAISS: disabled (CSV lexical fallback)"
fi

NO_KG_SENTINEL="${AGENT0_ROOT}/storage/kg/__ablation_missing_kg__.csv"

# 按实验隔离时：curriculum_tmp = 仅 curriculum RL；generated_triplets.csv = 仅 data curation 写入，供 executor KG_EXTRA。
KG_CURRICULUM_TMP_DIR=""
KG_STABLE_EXTRA_CSV=""
if [[ "${ISOLATE_KG_TO_EXPERIMENT}" == "true" ]]; then
    KG_GENERATED_EXPERIMENT_ROOT="${STORAGE_PATH}/kg_generated/${EXPERIMENT_NAME}"
    KG_CURRICULUM_TMP_DIR="${KG_GENERATED_EXPERIMENT_ROOT}/curriculum_tmp"
    KG_STABLE_EXTRA_CSV="${KG_GENERATED_EXPERIMENT_ROOT}/generated_triplets.csv"
    mkdir -p "${KG_CURRICULUM_TMP_DIR}" "${KG_GENERATED_EXPERIMENT_ROOT}"
    KG_PATH="${KG_STABLE_EXTRA_CSV}"
    log "isolate_kg_to_experiment: experiment_root=${KG_GENERATED_EXPERIMENT_ROOT}"
    log "isolate_kg_to_experiment: curriculum-only tmp -> ${KG_CURRICULUM_TMP_DIR}/generated_triplets.csv (reward-gated)"
    log "isolate_kg_to_experiment: data-curation / executor extra ONLY -> ${KG_PATH}"
else
    log "Note: ISOLATE_KG_TO_EXPERIMENT=false — curriculum triplet CSV defaults to repo storage/kg_generated (shared across experiments unless KG_GENERATED_DIR is set manually)."
fi

export KG_EXTRA_CSV_PATH="$KG_PATH"
export KG_CSV_PATH="${KG_CSV_PATH}"
export EXEC_TOOL_TYPES="${EXEC_TOOL_TYPES:-kg_search}"
export EVAL_TOOL_TYPES="${EVAL_TOOL_TYPES:-kg_search}"

EXEC_KG_CSV="${KG_CSV_PATH}"
EXEC_KG_EXTRA="${KG_PATH}"
case "${EXECUTOR_KG_MODE}" in
    both) ;;
    extra_only)
        EXEC_KG_CSV="${NO_KG_SENTINEL}"
        ;;
    base_only)
        EXEC_KG_EXTRA="${NO_KG_SENTINEL}"
        ;;
esac

if [[ -z "${EXECUTOR_TOOL_TYPES}" ]]; then
    # Default historically included tavily_search; rebuttal runs source medzero_env.sh
    # with REBUTTAL_DISABLE_TAVILY=1 and force kg_search-only below.
    EXECUTOR_TOOL_TYPES="tavily_search,kg_search"
fi
if [[ -z "${EVAL_TOOL_TYPES}" ]]; then
    EVAL_TOOL_TYPES="${EXECUTOR_TOOL_TYPES}"
fi

# Hard override when Tavily quota is exhausted (see scripts/medzero_env.sh).
if [[ "${REBUTTAL_DISABLE_TAVILY:-0}" == "1" ]]; then
    EXECUTOR_TOOL_TYPES="kg_search"
    EVAL_TOOL_TYPES="kg_search"
    log "REBUTTAL_DISABLE_TAVILY=1: forcing EXECUTOR/EVAL tool types to kg_search only"
fi

export EXEC_TOOL_TYPES="${EXECUTOR_TOOL_TYPES}"
export EVAL_TOOL_TYPES="${EVAL_TOOL_TYPES}"

###############################################################################
# Helper 函数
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

resolve_curriculum_hf_ckpt_dir() {
    local iter_model_dir="$1"
    local prefer_previous="${2:-true}"
    [[ -d "${iter_model_dir}" ]] || return 1

    local latest_file latest_step start_step
    latest_file="${iter_model_dir}/latest_global_step.txt"
    latest_step=""

    if [[ -f "${latest_file}" ]]; then
        latest_step="$(tr -d ' \t\r\n' < "${latest_file}" || true)"
        if [[ ! "${latest_step}" =~ ^[0-9]+$ ]]; then
            latest_step=""
        fi
    fi

    if [[ -z "${latest_step}" ]]; then
        latest_step="$(find "${iter_model_dir}" -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | \
            sed -E 's#.*/global_step_([0-9]+)$#\1#' | sort -n | tail -n 1 || true)"
        if [[ ! "${latest_step}" =~ ^[0-9]+$ ]]; then
            return 1
        fi
    fi

    if [[ "${prefer_previous}" == "true" ]]; then
        start_step=$(( latest_step - 1 ))
    else
        start_step=$(( latest_step ))
    fi

    local step hf_dir
    for ((step=start_step; step>=0; step--)); do
        hf_dir="${iter_model_dir}/global_step_${step}/actor/huggingface"
        if is_valid_hf_ckpt_dir "${hf_dir}"; then
            echo "${hf_dir}"
            return 0
        fi
    done

    if [[ "${prefer_previous}" == "true" ]]; then
        hf_dir="${iter_model_dir}/global_step_${latest_step}/actor/huggingface"
        if is_valid_hf_ckpt_dir "${hf_dir}"; then
            echo "[pipeline] Only one checkpoint available, using latest: ${hf_dir}" >&2
            echo "${hf_dir}"
            return 0
        fi
    fi

    return 1
}

find_latest_valid_executor_ckpt() {
    local run_dir="$1"
    [[ -d "${run_dir}" ]] || return 1

    mapfile -t steps < <(find "${run_dir}" -maxdepth 1 -type d -name "global_step_*" 2>/dev/null | \
        sed -E 's#.*/global_step_([0-9]+)$#\1 \0#' | sort -k1,1nr | awk '{print $2}')

    local step_dir hf_dir
    for step_dir in "${steps[@]}"; do
        hf_dir="${step_dir}/actor/huggingface"
        if is_valid_hf_ckpt_dir "${hf_dir}"; then
            echo "${step_dir}"
            return 0
        fi
    done

    return 1
}

# 若尚无 data-curation 产出的扩展三元组表，则创建仅含表头的占位 CSV，便于 kg_search 合并逻辑存在文件。
ensure_data_curation_triplets_csv_placeholder() {
    [[ "${ISOLATE_KG_TO_EXPERIMENT}" == "true" ]] || return 0
    [[ -n "${KG_STABLE_EXTRA_CSV:-}" ]] || return 0
    python3 - "${KG_STABLE_EXTRA_CSV}" <<'PY'
import csv, os, sys

p = sys.argv[1]
os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
if os.path.isfile(p) and os.path.getsize(p) > 0:
    sys.exit(0)
with open(p, "w", newline="", encoding="utf-8") as f:
    csv.DictWriter(f, fieldnames=["head", "relation", "tail"]).writeheader()
PY
    log "ensure_data_curation_triplets_csv_placeholder: ${KG_STABLE_EXTRA_CSV}"
}

wait_for_valid_executor_ckpt() {
    local run_dir="$1"
    local timeout_s="${2:-600}"
    local interval_s="${3:-10}"

    local start_ts now_ts latest_checkpoint
    start_ts="$(date +%s)"

    while true; do
        latest_checkpoint="$(find_latest_valid_executor_ckpt "${run_dir}" || true)"
        if [[ -n "${latest_checkpoint}" ]]; then
            echo "${latest_checkpoint}"
            return 0
        fi

        now_ts="$(date +%s)"
        if (( now_ts - start_ts >= timeout_s )); then
            return 1
        fi

        log "Waiting for a valid executor HF checkpoint to appear under ${run_dir} (sleep ${interval_s}s)..."
        sleep "${interval_s}"
    done
}

run_with_conda() {
    local env=$1
    shift
    local cmd="$*"

    log "Running with conda env '${env}': ${cmd}"

    if ! command -v conda &> /dev/null; then
        if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
            source "${HOME}/anaconda3/etc/profile.d/conda.sh"
        elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
            source "${HOME}/miniconda3/etc/profile.d/conda.sh"
        elif [[ -f "/opt/conda/etc/profile.d/conda.sh" ]]; then
            source "/opt/conda/etc/profile.d/conda.sh"
        else
            log_error "Conda not found. Please ensure conda is installed and initialized."
            return 1
        fi
    else
        eval "$(conda shell.bash hook 2>/dev/null)" || true
    fi

    local env_path=""
    if [[ "${env}" == /* ]]; then
        env_path="${env}"
    else
        env_path=""
    fi

    if [[ -n "${env_path}" && -d "${env_path}" ]]; then
        conda activate "${env_path}" || {
            log_error "Failed to activate conda environment by path: ${env_path}"
            return 1
        }
    else
        conda activate "${env}" || {
            log_error "Failed to activate conda environment: ${env}"
            return 1
        }
        env_path="${CONDA_PREFIX:-}"
    fi

    # Pin PATH/python to the activated env. Parent scripts sometimes prepend another
    # env's bin (e.g. medzero-executor), which breaks curriculum vLLM (missing flask).
    if [[ -n "${env_path}" && -x "${env_path}/bin/python3" ]]; then
        export PATH="${env_path}/bin:${PATH}"
        export AGENT0_RESOLVED_PYTHON="${env_path}/bin/python3"
    else
        export AGENT0_RESOLVED_PYTHON="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
    fi
    if [[ -z "${AGENT0_RESOLVED_PYTHON}" ]]; then
        log_error "run_with_conda: cannot resolve python after activating '${env}'"
        conda deactivate || true
        return 1
    fi
    log "run_with_conda: AGENT0_RESOLVED_PYTHON=${AGENT0_RESOLVED_PYTHON} CONDA_PREFIX=${CONDA_PREFIX:-}"

    # Slurm often sets ROCR_VISIBLE_DEVICES / GPU_DEVICE_ORDINAL with CUDA_VISIBLE_DEVICES;
    # Ray/verl/vLLM then may fail CUDA init. Strip ROCm vars in every conda-wrapped stage.
    unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL 2>/dev/null || true

    eval "$cmd"
    local exit_code=$?

    conda deactivate || true

    return $exit_code
}

save_experiment_config() {
    local config_dir="$1"
    mkdir -p "${config_dir}"

    local config_file="${config_dir}/experiment_config.txt"
    local timestamp
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')

    {
        echo "=========================================="
        echo " Experiment Config"
        echo " Saved at : ${timestamp}"
        echo "=========================================="
        echo ""

        echo "--- Command Line ---"
        echo "Script    : $0"
        echo "Arguments : ${ORIGINAL_ARGS[*]}"
        echo ""

        echo "--- Experiment Identity ---"
        echo "EXPERIMENT_NAME              : ${EXPERIMENT_NAME}"
        echo "CURRICULUM_EXPERIMENT_NAME   : ${CURRICULUM_EXPERIMENT_NAME}"
        echo "EXERCUTOR_EXPERIMENT_NAME    : ${EXERCUTOR_EXPERIMENT_NAME}"
        echo ""

        echo "--- Models ---"
        echo "BASE_EXECUTOR_MODEL          : ${BASE_EXECUTOR_MODEL}"
        echo "BASE_CURRICULUM_MODEL        : ${BASE_CURRICULUM_MODEL}"
        echo ""

        echo "--- Training Config ---"
        echo "NUM_ITERATIONS               : ${NUM_ITERATIONS}"
        echo "NUM_SAMPLES_PER_ITER         : ${NUM_SAMPLES_PER_ITER}"
        echo "CURRICULUM_TOTAL_EPOCHS      : ${CURRICULUM_TOTAL_EPOCHS:-<script default>}"
        echo "EXECUTOR_TOTAL_EPOCHS        : ${EXECUTOR_TOTAL_EPOCHS:-<script default>}"
        echo ""

        echo "--- Resume Config ---"
        echo "RESUME_FROM_ITER             : ${RESUME_FROM_ITER}"
        echo "RESUME_STAGE                 : ${RESUME_STAGE}"
        echo ""

        echo "--- Paths ---"
        echo "STORAGE_PATH                 : ${STORAGE_PATH}"
        echo "KG_PATH                      : ${KG_PATH}"
        echo "EXECUTOR_ROOT                : ${EXECUTOR_ROOT}"
        echo "CURRICULUM_ROOT              : ${CURRICULUM_ROOT}"
        echo "EXECUTOR_CHECKPOINT_DIR      : ${EXECUTOR_CHECKPOINT_DIR}"
        echo ""

        echo "--- Conda Envs ---"
        echo "CURRICULUM_CONDA_ENV         : ${CURRICULUM_CONDA_ENV}"
        echo "EXECUTOR_CONDA_ENV           : ${EXECUTOR_CONDA_ENV}"
        echo ""

        echo "--- Flags ---"
        echo "SKIP_EVALUATION              : ${SKIP_EVALUATION}"
        echo ""

        echo "--- Git Info ---"
        if git -C "${AGENT0_ROOT}" rev-parse HEAD &>/dev/null; then
            echo "Git commit  : $(git -C "${AGENT0_ROOT}" rev-parse HEAD)"
            echo "Git branch  : $(git -C "${AGENT0_ROOT}" rev-parse --abbrev-ref HEAD)"
            echo "Git status  :"
            git -C "${AGENT0_ROOT}" status --short | sed 's/^/  /'
        else
            echo "(not a git repo or git not available)"
        fi
        echo ""

        echo "--- Runtime ---"
        echo "GPU_IDS     : ${GPU_IDS}"
        echo "VLLM_SERVERS: ${VLLM_SERVERS}"
        echo "VLLM_BASE_PORT: ${VLLM_BASE_PORT}"
        echo ""
        echo "--- MedZERO switches ---"
        echo "ABLATION_PRESET              : ${ABLATION_PRESET:-<none>}"
        echo "EXECUTOR_TOOL_TYPES          : ${EXECUTOR_TOOL_TYPES}"
        echo "EVAL_TOOL_TYPES              : ${EVAL_TOOL_TYPES}"
        echo "MED_CURRICULUM_APPEND_TRIPLETS: ${MED_CURRICULUM_APPEND_TRIPLETS}"
        echo "MED_TRIPLET_ADMISSION_MODE  : ${MED_TRIPLET_ADMISSION_MODE}"
        echo "MED_TRIPLET_RANDOM_SEED     : ${MED_TRIPLET_RANDOM_SEED}"
        echo "MEDZERO_SEED                : ${MEDZERO_SEED}"
        echo "MED_NUM_OPTIONS             : ${MED_NUM_OPTIONS}"
        echo "EXECUTOR_KG_MODE             : ${EXECUTOR_KG_MODE}"
        echo "ISOLATE_KG_TO_EXPERIMENT     : ${ISOLATE_KG_TO_EXPERIMENT}"
        echo "EXEC_KG_CSV (executor train) : ${EXEC_KG_CSV}"
        echo "EXEC_KG_EXTRA (executor train): ${EXEC_KG_EXTRA}"
        echo "KG_GENERATED_DIR             : ${KG_GENERATED_DIR:-<unset during log; set per-stage>}"
        echo "KG_CURRICULUM_TMP_DIR        : ${KG_CURRICULUM_TMP_DIR:-<n/a>}"
        echo "KG_STABLE_EXTRA_CSV          : ${KG_STABLE_EXTRA_CSV:-<n/a>}"
        echo "KG_DATA_CURATION_EXTRA_TRIPLETS_CSV: ${KG_DATA_CURATION_EXTRA_TRIPLETS_CSV:-<n/a>}"
        echo "MED_CURRICULUM_TRIPLET_MIN_OVERALL: ${MED_CURRICULUM_TRIPLET_MIN_OVERALL:-<unset>}"

    } > "${config_file}"

    log "✓ Experiment config saved to: ${config_file}"
}

###############################################################################
# 主训练循环
###############################################################################

log "=========================================="
log "MedZERO pipeline"
log "=========================================="
log "Base Reasoner model:        ${BASE_EXECUTOR_MODEL}"
log "Base Examiner model:        ${BASE_CURRICULUM_MODEL}"
log "Experiment Name:            ${EXPERIMENT_NAME}"
log "  └─ Examiner:              ${CURRICULUM_EXPERIMENT_NAME}"
log "  └─ Reasoner (run name):   ${EXERCUTOR_EXPERIMENT_NAME}"
log "Number of Iterations:       ${NUM_ITERATIONS}"
log "Samples per Iteration:      ${NUM_SAMPLES_PER_ITER}"
log "Storage Path:               ${STORAGE_PATH}"
log "KG extra (executor / data-curation CSV): ${KG_PATH}"
log "Reasoner KG CSV:            ${EXEC_KG_CSV}"
log "Reasoner KG extra:          ${EXEC_KG_EXTRA}"
log "Reasoner checkpoint root:   ${EXECUTOR_CHECKPOINT_DIR}"
log "Examiner total_epochs:      ${CURRICULUM_TOTAL_EPOCHS:-<default>}"
log "Reasoner total_epochs:      ${EXECUTOR_TOTAL_EPOCHS:-<default>}"
log "Resume:                     iter=${RESUME_FROM_ITER}, stage=${RESUME_STAGE}"
log "Conda env (Examiner):       ${CURRICULUM_CONDA_ENV}"
log "Conda env (Reasoner):       ${EXECUTOR_CONDA_ENV}"
log "GPU IDs:                    ${GPU_IDS}"
log "Med-kg vLLM GPU IDs:        ${MED_VLLM_GPUS}"
log "vLLM servers:               ${VLLM_SERVERS}"
log "Only stage:                 ${ONLY_STAGE}"
log "Ablation preset:            ${ABLATION_PRESET:-<none>}"
log "EXEC_TOOL_TYPES:            ${EXECUTOR_TOOL_TYPES}"
log "EVAL_TOOL_TYPES:            ${EVAL_TOOL_TYPES}"
log "MED_CURRICULUM_APPEND_TRIPLETS: ${MED_CURRICULUM_APPEND_TRIPLETS}"
log "EXECUTOR_KG_MODE:           ${EXECUTOR_KG_MODE}"
log "isolate_kg_to_experiment:   ${ISOLATE_KG_TO_EXPERIMENT}"
if [[ "${ISOLATE_KG_TO_EXPERIMENT}" == "true" ]]; then
    log "KG triplet layout: curriculum_tmp=${KG_CURRICULUM_TMP_DIR} | data_curation_executor_extra=${KG_STABLE_EXTRA_CSV}"
fi
log "=========================================="

save_experiment_config "${RUN_OUTPUT_DIR}"

current_executor_model="${BASE_EXECUTOR_MODEL}"
current_curriculum_model="${BASE_CURRICULUM_MODEL}"

EXECUTOR_TRAIN_SCRIPT="${EXECUTOR_ROOT}/examples/train/med/executor_train.sh"

CURRICULUM_EPOCH_ARGS=""
if [[ -n "${CURRICULUM_TOTAL_EPOCHS}" ]]; then
    CURRICULUM_EPOCH_ARGS="--total_epochs ${CURRICULUM_TOTAL_EPOCHS}"
fi
EXECUTOR_EPOCH_ARGS=""
if [[ -n "${EXECUTOR_TOTAL_EPOCHS}" ]]; then
    EXECUTOR_EPOCH_ARGS="--total_epochs ${EXECUTOR_TOTAL_EPOCHS}"
fi

for ((iter=1; iter<=NUM_ITERATIONS; iter++)); do
    if [[ $iter -lt $RESUME_FROM_ITER ]]; then
        log "Skipping iteration ${iter} (resume from ${RESUME_FROM_ITER})"
        continue
    fi

    ITER_EXECUTOR_CHECKPOINT_DIR="${EXECUTOR_CHECKPOINT_ROOT}/${EXERCUTOR_EXPERIMENT_NAME}/${EXERCUTOR_EXPERIMENT_NAME}_iter${iter}"
    PREV_EXECUTOR_CHECKPOINT_DIR="${EXECUTOR_CHECKPOINT_ROOT}/${EXERCUTOR_EXPERIMENT_NAME}/${EXERCUTOR_EXPERIMENT_NAME}_iter$((iter-1))"

    if [[ $iter -eq $RESUME_FROM_ITER && $RESUME_FROM_ITER -gt 0 ]]; then
        if [[ "${RESUME_STAGE}" == "data" || "${RESUME_STAGE}" == "executor" ]]; then
            curriculum_iter_dir="${AGENT0_CURRICULUM_MODELS_DIR:-${STORAGE_PATH}/models}/${CURRICULUM_EXPERIMENT_NAME}_iter${iter}"
            resolved_curriculum_hf="$(resolve_curriculum_hf_ckpt_dir "${curriculum_iter_dir}" true || true)"
            if [[ -z "${resolved_curriculum_hf}" ]]; then
                resolved_curriculum_hf="$(resolve_curriculum_hf_ckpt_dir "${curriculum_iter_dir}" false || true)"
            fi
            if [[ -n "${resolved_curriculum_hf}" ]]; then
                current_curriculum_model="${resolved_curriculum_hf}"
            else
                log_error "Resume: no valid merged HF curriculum ckpt under ${curriculum_iter_dir}"
                exit 1
            fi
        fi
        if [[ $((iter-1)) -gt 0 && -d "$PREV_EXECUTOR_CHECKPOINT_DIR" ]]; then
            latest_checkpoint="$(find_latest_valid_executor_ckpt "$PREV_EXECUTOR_CHECKPOINT_DIR" || true)"
            if [[ -n "$latest_checkpoint" ]]; then
                current_executor_model="${latest_checkpoint}/actor/huggingface"
                log "Restored executor model from previous iter: ${current_executor_model}"
            fi
        fi
    fi

    log ""
    log "=========================================="
    log "Starting Iteration ${iter}/${NUM_ITERATIONS}"
    log "=========================================="

    # ========================================================================
    # Step 1: Curriculum Training
    # ========================================================================
    if [[ "${ONLY_STAGE}" == "all" || "${ONLY_STAGE}" == "curriculum" ]]; then
    log "=== Iteration ${iter}: Examiner training ==="

    curriculum_iter_dir="${AGENT0_CURRICULUM_MODELS_DIR:-${STORAGE_PATH}/models}/${CURRICULUM_EXPERIMENT_NAME}_iter${iter}"
    # Prefer penultimate *valid HF weights* (not tokenizer-only FSDP side dumps).
    curriculum_checkpoint_path="$(resolve_curriculum_hf_ckpt_dir "${curriculum_iter_dir}" true || true)"

    if [[ $iter -eq $RESUME_FROM_ITER && ( "${RESUME_STAGE}" == "data" || "${RESUME_STAGE}" == "executor" ) ]]; then
        if is_valid_hf_ckpt_dir "${curriculum_checkpoint_path}"; then
            log "Resuming from stage '${RESUME_STAGE}': using existing curriculum model at ${curriculum_checkpoint_path}"
            current_curriculum_model="$curriculum_checkpoint_path"
        else
            log_error "Resume requested at stage '${RESUME_STAGE}', but no valid merged HF curriculum ckpt under: ${curriculum_iter_dir}"
            exit 1
        fi
    elif is_valid_hf_ckpt_dir "${curriculum_checkpoint_path}"; then
        log "Examiner model already exists at ${curriculum_checkpoint_path}, skipping training"
        current_curriculum_model="$curriculum_checkpoint_path"
    else
        if [[ "${ISOLATE_KG_TO_EXPERIMENT}" == "true" ]]; then
            rm -f "${KG_CURRICULUM_TMP_DIR}/generated_triplets.csv"
            export KG_GENERATED_DIR="${KG_CURRICULUM_TMP_DIR}"
            log "Examiner: reset single tmp triplet CSV for this run; KG_GENERATED_DIR=${KG_GENERATED_DIR}"
        fi
        cd "$CURRICULUM_ROOT"

        if [[ $iter -eq 1 ]]; then
            log "Iteration 1: cold-start curriculum training with base models"
            run_with_conda "${CURRICULUM_CONDA_ENV}" \
                "bash scripts/medical/curriculum_train_dxl.sh \
                    --iteration ${iter} \
                    --experiment_name '${CURRICULUM_EXPERIMENT_NAME}' \
                    --curriculum_model '${current_curriculum_model}' \
                    --executor_model '${current_executor_model}' \
                    --executor_run_name '${EXERCUTOR_EXPERIMENT_NAME}' \
                    --executor_checkpoint_root '${EXECUTOR_CHECKPOINT_ROOT}' \
                    --gpu_ids '${GPU_IDS}' \
                    --vllm_gpu_ids '${MED_VLLM_GPUS}' \
                    --vllm_servers '${VLLM_SERVERS}' \
                    --seed '${SEED}' \
                    ${CURRICULUM_EPOCH_ARGS}"
        else
            log "Iteration ${iter}: continuing curriculum training (models resolved internally)"
            run_with_conda "${CURRICULUM_CONDA_ENV}" \
                "bash scripts/medical/curriculum_train_dxl.sh \
                    --iteration ${iter} \
                    --experiment_name '${CURRICULUM_EXPERIMENT_NAME}' \
                    --executor_run_name '${EXERCUTOR_EXPERIMENT_NAME}' \
                    --executor_checkpoint_root '${EXECUTOR_CHECKPOINT_ROOT}' \
                    --gpu_ids '${GPU_IDS}' \
                    --vllm_gpu_ids '${MED_VLLM_GPUS}' \
                    --vllm_servers '${VLLM_SERVERS}' \
                    --seed '${SEED}' \
                    ${CURRICULUM_EPOCH_ARGS}"
        fi

        # Re-resolve AFTER merge: FSDP often writes tokenizer-only dirs at earlier steps;
        # model_merger writes real weights under the step it merged (often latest).
        curriculum_checkpoint_path="$(resolve_curriculum_hf_ckpt_dir "${curriculum_iter_dir}" true || true)"
        if [[ -z "${curriculum_checkpoint_path}" ]]; then
            curriculum_checkpoint_path="$(resolve_curriculum_hf_ckpt_dir "${curriculum_iter_dir}" false || true)"
        fi
        if is_valid_hf_ckpt_dir "${curriculum_checkpoint_path}"; then
            log "Examiner training completed: ${curriculum_checkpoint_path}"
            current_curriculum_model="$curriculum_checkpoint_path"
        else
            log_error "Examiner training failed: no valid merged HF weights under ${curriculum_iter_dir}"
            exit 1
        fi
    fi
    else
        log "=== Iteration ${iter}: skip Examiner training (only_stage=${ONLY_STAGE}) ==="
    fi

    # ========================================================================
    # Step 2: Data Curation (Question Generation + Evaluation + Upload)
    # ========================================================================
    if [[ "${ONLY_STAGE}" == "all" || "${ONLY_STAGE}" == "data" || "${ONLY_STAGE}" == "executor" ]]; then
    log "=== Iteration ${iter}: Data Curation ==="

    if [[ "${ISOLATE_KG_TO_EXPERIMENT}" == "true" ]]; then
        export KG_GENERATED_DIR="$(dirname "${KG_STABLE_EXTRA_CSV}")"
        export KG_DATA_CURATION_EXTRA_TRIPLETS_CSV="${KG_STABLE_EXTRA_CSV}"
        ensure_data_curation_triplets_csv_placeholder
        log "Data curation: executor KG extra = data-gen triplets ONLY -> ${KG_STABLE_EXTRA_CSV} (KG_DATA_CURATION_EXTRA_TRIPLETS_CSV)"
        log "Data curation: curriculum RL triplets stay under ${KG_CURRICULUM_TMP_DIR}/ (not merged here)"
    fi

    iter_experiment_name="${EXERCUTOR_EXPERIMENT_NAME}_iter${iter}"
    iter_train_parquet="${STORAGE_PATH}/generated_question/${iter_experiment_name}/train.parquet"

    cd "$CURRICULUM_ROOT"

    if [[ $iter -eq $RESUME_FROM_ITER && "${RESUME_STAGE}" == "executor" ]]; then
        if [[ -f "${iter_train_parquet}" ]]; then
            log "Resuming from stage 'executor': reusing existing train data: ${iter_train_parquet}"
            train_data_path="${iter_train_parquet}"
        else
            log_error "Resume requested at stage 'executor', but train.parquet not found: ${iter_train_parquet}"
            exit 1
        fi
    else
        log "Generating ${NUM_SAMPLES_PER_ITER} questions..."
        export VLLM_DISABLE_COMPILE_CACHE=1
        # ↓↓↓ 新增：传入 GPU_IDS 作为第4个参数
        run_with_conda "${CURRICULUM_CONDA_ENV}" \
            "bash question_generate/question_generate_med.bash '${current_curriculum_model}' '${NUM_SAMPLES_PER_ITER}' '${iter_experiment_name}' '${GPU_IDS}'"

        log "Evaluating generated questions..."
        # ↓↓↓ 新增：传入 GPU_IDS 作为第3个参数
        run_with_conda "${CURRICULUM_CONDA_ENV}" \
            "bash question_evaluate/evaluate_med.sh '${current_executor_model}' '${iter_experiment_name}' '${GPU_IDS}'"

        log "Uploading and filtering data..."
        train_data_path=$(run_with_conda "${CURRICULUM_CONDA_ENV}" \
            "python question_evaluate/upload_med.py --max_score 0.8 --min_score 0.3 --experiment_name '${iter_experiment_name}'" | tail -1)
    fi

    if [[ -z "$train_data_path" ]] || [[ ! -f "$train_data_path" ]]; then
        log_error "✗ Data upload failed: train.parquet not found"
        exit 1
    fi

    log "✓ Data curation completed: ${train_data_path}"
    else
        log "=== Iteration ${iter}: Skip Data Curation (only_stage=${ONLY_STAGE}) ==="
    fi

    # ========================================================================
    # Step 3: Executor Training
    # ========================================================================
    if [[ "${ONLY_STAGE}" == "all" || "${ONLY_STAGE}" == "executor" ]]; then
    log "=== Iteration ${iter}: Executor Training ==="

    if [[ "${ISOLATE_KG_TO_EXPERIMENT}" == "true" ]]; then
        export KG_GENERATED_DIR="$(dirname "${KG_STABLE_EXTRA_CSV}")"
        export KG_DATA_CURATION_EXTRA_TRIPLETS_CSV="${KG_STABLE_EXTRA_CSV}"
        log "Executor: KG_EXTRA = ${KG_STABLE_EXTRA_CSV} (data-curation triplets only; curriculum_tmp not used)"
    fi

    if [[ ! -f "$EXECUTOR_TRAIN_SCRIPT" ]]; then
        log_error "Reasoner training script not found: ${EXECUTOR_TRAIN_SCRIPT}"
        exit 1
    fi

    if [[ "${EXECUTOR_MULTINODE:-0}" != "1" ]]; then
        export MY_HOST_IP="${EXECUTOR_DIST_MASTER_ADDR:-127.0.0.1}"
        export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
    fi
    export MED_EXECUTOR_VAL_STRICT_REPO="${MED_EXECUTOR_VAL_STRICT_REPO:-1}"

    cd "$EXECUTOR_ROOT"

    existing_executor_ckpt="$(find_latest_valid_executor_ckpt "${ITER_EXECUTOR_CHECKPOINT_DIR}" || true)"
    executor_ckpt_step=0
    if [[ -f "${ITER_EXECUTOR_CHECKPOINT_DIR}/latest_checkpointed_iteration.txt" ]]; then
        executor_ckpt_step="$(tr -cd '0-9' < "${ITER_EXECUTOR_CHECKPOINT_DIR}/latest_checkpointed_iteration.txt" || true)"
        executor_ckpt_step="${executor_ckpt_step:-0}"
    fi
    # Mid-run HF must NOT skip training; resume_mode=auto continues.
    # With 3-epoch runs (~27-30 steps), default done threshold is 25 (override via MED_EXECUTOR_MIN_DONE_STEPS).
    min_done_steps="${MED_EXECUTOR_MIN_DONE_STEPS:-25}"
    skip_executor_train=0
    if [[ -n "${existing_executor_ckpt}" ]]; then
        if [[ "${executor_ckpt_step}" -gt 0 && "${executor_ckpt_step}" -lt "${min_done_steps}" ]]; then
            log "Executor ckpt exists but incomplete (step=${executor_ckpt_step} < ${min_done_steps}); continue training (auto-resume)."
        elif [[ $iter -eq $RESUME_FROM_ITER && $RESUME_FROM_ITER -gt 0 && "${RESUME_STAGE}" == "executor" && "${executor_ckpt_step}" -lt "${min_done_steps}" ]]; then
            log "Executor ckpt exists (step=${executor_ckpt_step}) but resume_stage=executor; continue training (auto-resume)."
        else
            skip_executor_train=1
            current_executor_model="${existing_executor_ckpt}/actor/huggingface"
            log "Executor checkpoint already exists for iter${iter} (step=${executor_ckpt_step}), skipping training."
            log "  Using: ${current_executor_model}"
        fi
    fi

    if [[ "${skip_executor_train}" -eq 0 ]]; then
        if [[ $iter -eq 1 ]]; then
            log "Iteration 1: executor training with base model ${BASE_EXECUTOR_MODEL}"
            # ↓↓↓ 新增：传入 --gpu_ids
            run_with_conda "${EXECUTOR_CONDA_ENV}" \
                "bash '${EXECUTOR_TRAIN_SCRIPT}' \
                    --iteration ${iter} \
                    --model_name '${BASE_EXECUTOR_MODEL}' \
                    --base_run_name '${EXERCUTOR_EXPERIMENT_NAME}' \
                    --train_data '${train_data_path}' \
                    --kg_csv_path '${EXEC_KG_CSV}' \
                    --kg_extra_csv_path '${EXEC_KG_EXTRA}' \
                    --checkpoint_root '${EXECUTOR_CHECKPOINT_ROOT}' \
                    --checkpoint_name '${EXERCUTOR_EXPERIMENT_NAME}' \
                    --gpu_ids '${GPU_IDS}' \
                    --seed '${SEED}' \
                    ${EXECUTOR_EPOCH_ARGS}"
        else
            log "Iteration ${iter}: executor training (model resolved internally)"
            # ↓↓↓ 新增：传入 --gpu_ids
            run_with_conda "${EXECUTOR_CONDA_ENV}" \
                "bash '${EXECUTOR_TRAIN_SCRIPT}' \
                    --iteration ${iter} \
                    --base_run_name '${EXERCUTOR_EXPERIMENT_NAME}' \
                    --train_data '${train_data_path}' \
                    --checkpoint_root '${EXECUTOR_CHECKPOINT_ROOT}' \
                    --kg_csv_path '${EXEC_KG_CSV}' \
                    --kg_extra_csv_path '${EXEC_KG_EXTRA}' \
                    --checkpoint_name '${EXERCUTOR_EXPERIMENT_NAME}' \
                    --gpu_ids '${GPU_IDS}' \
                    --seed '${SEED}' \
                    ${EXECUTOR_EPOCH_ARGS}"
        fi

        if [[ -d "${ITER_EXECUTOR_CHECKPOINT_DIR}" ]]; then
            latest_checkpoint="$(wait_for_valid_executor_ckpt "${ITER_EXECUTOR_CHECKPOINT_DIR}" 900 10 || true)"
            if [[ -n "${latest_checkpoint}" ]]; then
                current_executor_model="${latest_checkpoint}/actor/huggingface"
                log "✓ Executor training completed (valid ckpt): ${current_executor_model}"
            else
                log_error "✗ No valid HF checkpoint found under ${ITER_EXECUTOR_CHECKPOINT_DIR}"
                find "${ITER_EXECUTOR_CHECKPOINT_DIR}" -maxdepth 2 -type d -name "global_step_*" 2>/dev/null \
                    | sort -V | tail -n 20 || true
                exit 1
            fi
        else
            log_error "✗ Executor checkpoint directory not found: ${ITER_EXECUTOR_CHECKPOINT_DIR}"
            exit 1
        fi
    fi
    else
        log "=== Iteration ${iter}: Skip Executor Training (only_stage=${ONLY_STAGE}) ==="
    fi

    log "✓ Iteration ${iter} completed"
done

# ========================================================================
# Final Evaluation
# ========================================================================
if ! ${SKIP_EVALUATION}; then
    log ""
    log "=========================================="
    log "Final Evaluation"
    log "=========================================="

    cd "$EXECUTOR_ROOT"

    eval_script="${EXECUTOR_ROOT}/examples/test/med_test_with_tools.sh"
    if [[ -f "$eval_script" ]]; then
        run_with_conda "${EXECUTOR_CONDA_ENV}" \
            "export KG_CSV_PATH='${EXEC_KG_CSV}'; export KG_EXTRA_CSV_PATH='${EXEC_KG_EXTRA}'; export EVAL_TOOL_TYPES='${EVAL_TOOL_TYPES}'; bash '${eval_script}' \
                --model_dir '${current_executor_model}' \
                --experiment_name '${EXPERIMENT_NAME}' \
                --gpu_ids '${GPU_IDS}'"

        log "✓ Final evaluation completed"
    else
        log_error "✗ Evaluation script not found: ${eval_script}"
    fi
else
    log "Skipping final evaluation."
fi

log ""
log "=========================================="
log "Pipeline finished successfully!"
log "=========================================="