#!/usr/bin/env bash
# 仅结束 start.sh / start_singleGPU.sh 为本 RUN_ID 写入的数学工具 vLLM（勿用 pkill python，以免同机其他任务被误杀）
# shellcheck shell=bash

# 在 bash vllm_service_init/start.sh 之后调用，把端口列表 export 给 Ray 内 curriculum_reward
agent0_export_curriculum_tool_ports_from_run_id() {
  local rid="${RUN_ID:-}"
  [[ -z "${rid}" ]] && return 0
  local pf="/tmp/agent0_curriculum_tool_ports_${rid}.txt"
  [[ -f "${pf}" ]] || return 0
  export AGENT0_CURRICULUM_TOOL_PORTS="$(tr -d '[:space:]' <"${pf}")"
}

agent0_kill_math_vllm_servers() {
  local rid="${RUN_ID:-}"
  [[ -z "${rid}" ]] && return 0
  local f="/tmp/agent0_math_vllm_pids_${rid}.txt"
  [[ ! -f "${f}" ]] && return 0
  local pid
  while IFS= read -r pid; do
    [[ -z "${pid}" ]] && continue
    if kill -0 "${pid}" 2>/dev/null; then
      kill -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done < "${f}"
  rm -f "${f}" 2>/dev/null || true
  rm -f "/tmp/agent0_curriculum_tool_ports_${rid}.txt" 2>/dev/null || true
}
