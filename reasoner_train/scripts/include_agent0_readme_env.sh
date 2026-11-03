#!/usr/bin/env bash
# shellcheck shell=bash
# =============================================================================
# Reasoner training and evaluation environment.
# Existing exports are left unchanged. Set secrets in the environment.
#
# 用法（在设定 REASONER_TRAIN_ROOT 后 source；或直接从本文件所在目录推断）:
#   REASONER_TRAIN_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # 从 examples/test 向上两级
#   source "${REASONER_TRAIN_ROOT}/scripts/include_agent0_readme_env.sh"
# =============================================================================

_REASONER_TRAIN_ROOT="${REASONER_TRAIN_ROOT:-}"
if [[ -z "${_REASONER_TRAIN_ROOT}" ]]; then
  _here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
  if [[ "$(basename "${_here}")" == "scripts" ]]; then
    _REASONER_TRAIN_ROOT="$(cd "${_here}/.." && pwd)"
  fi
fi
if [[ -z "${_REASONER_TRAIN_ROOT}" ]]; then
  echo "[include_agent0_readme_env] WARN: 请 export REASONER_TRAIN_ROOT 或从 reasoner_train/scripts/ 下 source 本文件。" >&2
  unset _here _REASONER_TRAIN_ROOT
  return 0 2>/dev/null || exit 0
fi

_AGENT0_ROOT="$(cd "${_REASONER_TRAIN_ROOT}/.." && pwd)"
export AGENT0_ARTIFACT_ROOT="${AGENT0_ARTIFACT_ROOT:-${_AGENT0_ROOT}/artifacts}"
export STORAGE_PATH="${STORAGE_PATH:-${AGENT0_ARTIFACT_ROOT}/data}"
export HUGGINGFACENAME="${HUGGINGFACENAME:-}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
export MEDZERO_ROOT="${MEDZERO_ROOT:-${_AGENT0_ROOT}}"

# README §5.1 / med 脚本常用 KG 路径（仅在未设置时填充）
export KG_CSV_PATH="${KG_CSV_PATH:-${_AGENT0_ROOT}/storage/kg/kg.csv}"
export KG_EXTRA_CSV_PATH="${KG_EXTRA_CSV_PATH:-${_AGENT0_ROOT}/storage/kg_generated/generated_triplets.csv}"

unset _here _REASONER_TRAIN_ROOT _AGENT0_ROOT
