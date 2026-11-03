#!/usr/bin/env bash
# MedBrowseComp 消融：在两块单卡上并行跑一对实验，多轮串行（一轮内 GPU6+GPU7 同时各跑一个）。
# 用法：
#   bash examples/test/medbrowsecomp_ablation_sweep.sh
# 可选环境变量：MODEL_DIR、OUT_BASE、PYTHON_BIN、MASTER_LOG

set -euo pipefail
export PYTHONUNBUFFERED=1

EXECUTOR_TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AGENT0_ROOT="$(cd "${EXECUTOR_TRAIN_ROOT}/.." && pwd)"
: "${PYTHON_BIN:=python}"
: "${MODEL_DIR:?Set MODEL_DIR to a Reasoner checkpoint or a Hugging Face model id}"
: "${OUT_BASE:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/outputs/evaluation_medbrowsecomp}"
: "${EVAL_TOOL_SERVER_HEALTH_WAIT_SEC:=1200}"

export EXECUTOR_TRAIN_ROOT
EVAL_PY="${EXECUTOR_TRAIN_ROOT}/examples/test/eval_medbrowsecomp_with_tools.py"

RUN_TAG="${RUN_TAG:-medbrowse_ablation_$(date +%Y%m%d_%H%M%S)}"
MASTER_LOG="${MASTER_LOG:-${OUT_BASE}/${RUN_TAG}_master.log}"
mkdir -p "${OUT_BASE}"

if [[ -f "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${EXECUTOR_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh"
fi
if [[ -f "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${AGENT0_ROOT}/scripts/include_med_kg_faiss_env.sh"
fi

log() { echo "[$(date -Iseconds)] $*" | tee -a "${MASTER_LOG}"; }

run_one() {
  local gpu="$1" tag="$2" tool_types="$3" profile="$4" max_obs="$5"
  local out="${OUT_BASE}/${RUN_TAG}_${tag}"
  mkdir -p "${out}"
  log "START gpu=${gpu} tag=${tag} tools=${tool_types} profile=${profile} max_obs=${max_obs}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export EVAL_TOOL_SERVER_HEALTH_WAIT_SEC
    export PYTHONPATH="${EXECUTOR_TRAIN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    "${PYTHON_BIN}" "${EVAL_PY}" \
      --model_dir "${MODEL_DIR}" \
      --split MedBrowseComp_50 \
      --batch_size 1 \
      --tool_workers 8 \
      --tool_types "${tool_types}" \
      --max_turns 8 \
      --max_new_tokens 2048 \
      --max_model_len 16384 \
      --max_obs_length "${max_obs}" \
      --tensor_parallel_size 1 \
      --gpu_memory_utilization 0.78 \
      --force_tool_use \
      --prompt_profile "${profile}" \
      --out_jsonl "${out}/medbrowsecomp_MedBrowseComp_50.jsonl" \
      >>"${out}/nohup.log" 2>&1
    ec=$?
    log "END gpu=${gpu} tag=${tag} exit=${ec}"
    exit "${ec}"
  )
}

run_pair() {
  local g6="$1" t6="$2" tt6="$3" p6="$4" o6="$5"
  local g7="$6" t7="$7" tt7="$8" p7="$9" o7="${10}"
  run_one "${g6}" "${t6}" "${tt6}" "${p6}" "${o6}" &
  local pid6=$!
  run_one "${g7}" "${t7}" "${tt7}" "${p7}" "${o7}" &
  local pid7=$!
  wait "${pid6}" || { log "FAIL tag=${t6} (gpu ${g6})"; return 1; }
  wait "${pid7}" || { log "FAIL tag=${t7} (gpu ${g7})"; return 1; }
  log "PAIR_OK ${t6} + ${t7}"
}

log "MASTER RUN_TAG=${RUN_TAG} MODEL_DIR=${MODEL_DIR} MASTER_LOG=${MASTER_LOG}"

# Round1：加长 observation（预期对截断敏感任务帮助最大）
run_pair 6 r1_obs512   "tavily_search,kg_search" default 512 \
         7 r1_obs1024 "tavily_search,kg_search" default 1024

# Round2：路由 / 工具顺序偏置
run_pair 6 r2_route_web "tavily_search,kg_search" route_web_first 512 \
         7 r2_tav_bias "tavily_search,kg_search" tavily_bias 512

# Round3：证据约束 + 短查询习惯
run_pair 6 r3_strict "tavily_search,kg_search" strict_citations 512 \
         7 r3_compact "tavily_search,kg_search" compact_queries 512

# Round4：KG 说明 + 组合路由
run_pair 6 r4_kg_note "tavily_search,kg_search" kg_curriculum_note 512 \
         7 r4_route_tav "tavily_search,kg_search" route_plus_tavily_bias 768

# Round5：仅 Tavily（浏览题主通道）+ user 前缀提醒
run_pair 6 r5_tavily_only "tavily_search" default 512 \
         7 r5_tavily_userhint "tavily_search" user_reminder_web 512

# Round6：route_compact 双卡各一（可与前面互补）
run_pair 6 r6_route_compact "tavily_search,kg_search" route_compact 640 \
         7 r6_obs768_def "tavily_search,kg_search" default 768

log "ALL_ROUNDS_DONE RUN_TAG=${RUN_TAG}"
echo "汇总：各子目录 ${OUT_BASE}/${RUN_TAG}_*/nohup.log ；jsonl 首行 __summary__"
