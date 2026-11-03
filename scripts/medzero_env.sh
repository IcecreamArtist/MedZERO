#!/usr/bin/env bash
# Source from the repository root:
#   source scripts/medzero_env.sh
#
# Paths default to this clone. Checkpoints and generated data go under artifacts/.
# Put secrets in the environment (see .env.example). This file does not read key files.

_MEDZERO_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${_MEDZERO_SCRIPTS_DIR}/include_medzero_paths.sh"

export CURRICULUM_CONDA_ENV="${CURRICULUM_CONDA_ENV:-medzero-curriculum}"
export EXECUTOR_CONDA_ENV="${EXECUTOR_CONDA_ENV:-medzero-executor}"

export HF_HOME="${HF_HOME:-${AGENT0_HF_CACHE_ROOT}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"

export PYTHONPATH="${MEDZERO_ROOT}/executor_train:${MEDZERO_ROOT}/executor_train/verl${PYTHONPATH:+:${PYTHONPATH}}"

# Web search is optional. Leave TAVILY_API_KEY unset to train and evaluate with KG search only.
if [[ -f "${_MEDZERO_SCRIPTS_DIR}/include_med_kg_faiss_env.sh" ]]; then
  # shellcheck source=/dev/null
  source "${_MEDZERO_SCRIPTS_DIR}/include_med_kg_faiss_env.sh"
fi

unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES 2>/dev/null || true
unset _MEDZERO_SCRIPTS_DIR
