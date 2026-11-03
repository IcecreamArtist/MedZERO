#!/usr/bin/env bash
# Shared helpers for vanilla (math) curriculum checkpoints under AGENT0_CURRICULUM_MODELS_DIR（或 ${STORAGE_PATH}/models）/<save_path>。
# shellcheck shell=bash

resolve_curriculum_hf_dir() {
  local root="${1:?root dir required}"
  local latest_file="${root}/latest_global_step.txt"
  local step=""
  if [[ -f "${latest_file}" ]]; then
    step="$(tr -d '[:space:]' < "${latest_file}" || true)"
  fi
  if [[ -z "${step}" ]] || [[ ! "${step}" =~ ^[0-9]+$ ]]; then
    step="$(find "${root}" -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | \
      sed -E 's#.*/global_step_([0-9]+)$#\1#' | sort -n | tail -1 || true)"
  fi
  if [[ -z "${step}" ]] || [[ ! "${step}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  local s
  for ((s = step; s >= 0; s--)); do
    local hf="${root}/global_step_${s}/actor/huggingface"
    if [[ -f "${hf}/config.json" ]]; then
      echo "${hf}"
      return 0
    fi
  done
  return 1
}

merge_math_curriculum_actor() {
  local storage_path="$1"
  local save_path="$2"
  local models_root="${AGENT0_CURRICULUM_MODELS_DIR:-${storage_path}/models}"
  local merge_file="${models_root}/${save_path}/latest_global_step.txt"
  local merge_step=""
  if [[ -f "${merge_file}" ]]; then
    merge_step="$(tr -d '[:space:]' < "${merge_file}" || true)"
  fi
  if [[ -z "${merge_step}" ]] || [[ ! "${merge_step}" =~ ^[0-9]+$ ]]; then
    merge_step="$(find "${models_root}/${save_path}" -maxdepth 1 -type d -name 'global_step_*' 2>/dev/null | \
      sed -E 's#.*/global_step_([0-9]+)$#\1#' | sort -n | tail -1 || true)"
  fi
  if [[ -z "${merge_step}" ]] || [[ ! "${merge_step}" =~ ^[0-9]+$ ]]; then
    echo "❌ merge_math_curriculum_actor: cannot resolve step under ${models_root}/${save_path}" >&2
    return 1
  fi
  local merge_local_dir="${models_root}/${save_path}/global_step_${merge_step}/actor"
  if [[ ! -d "${merge_local_dir}" ]]; then
    echo "❌ merge_math_curriculum_actor: missing ${merge_local_dir}" >&2
    return 1
  fi
  echo "Merging from global_step_${merge_step}"
  python scripts/model_merger.py --local_dir "${merge_local_dir}"
}
