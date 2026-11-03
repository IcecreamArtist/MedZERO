#!/usr/bin/env bash
# 仅结束 start_med_kg.sh / start_med_eval.sh 写入的 vLLM（/tmp/vllm_pids_${RUN_ID}.txt），勿用 pkill python。
# shellcheck shell=bash

med_curriculum_kill_vllm_servers() {
  local rid="${RUN_ID:-}"
  [[ -z "${rid}" ]] && return 0
  local f="/tmp/vllm_pids_${rid}.txt"
  [[ ! -f "${f}" ]] && return 0
  local pid
  while IFS= read -r pid; do
    [[ -z "${pid}" ]] && continue
    if kill -0 "${pid}" 2>/dev/null; then
      kill -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done < "${f}"
  rm -f "${f}" 2>/dev/null || true
}
