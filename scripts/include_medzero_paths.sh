#!/usr/bin/env bash
# shellcheck shell=bash
# Default layout under this repository. Override any variable before sourcing.
#
#   artifacts/curriculum/models   Examiner checkpoints
#   artifacts/executor            Reasoner checkpoints
#   artifacts/huggingface         Hugging Face cache
#   artifacts/data                generated questions, parquet, temp files
#
# MEDZERO_ROOT is the repository root. AGENT0_ROOT is the same path, kept so the
# training stack can keep its existing variable name.

_MEDZERO_PATHS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MEDZERO_ROOT="${MEDZERO_ROOT:-$(cd "${_MEDZERO_PATHS_DIR}/.." && pwd)}"
export AGENT0_ROOT="${AGENT0_ROOT:-${MEDZERO_ROOT}}"

export MEDZERO_ARTIFACT_ROOT="${MEDZERO_ARTIFACT_ROOT:-${AGENT0_ARTIFACT_ROOT:-${MEDZERO_ROOT}/artifacts}}"
export AGENT0_ARTIFACT_ROOT="${AGENT0_ARTIFACT_ROOT:-${MEDZERO_ARTIFACT_ROOT}}"

export AGENT0_CURRICULUM_MODELS_DIR="${AGENT0_CURRICULUM_MODELS_DIR:-${MEDZERO_ARTIFACT_ROOT}/curriculum/models}"
export AGENT0_EXECUTOR_CKPT_BASE="${AGENT0_EXECUTOR_CKPT_BASE:-${MEDZERO_ARTIFACT_ROOT}/executor}"
export EXECUTOR_CHECKPOINT_ROOT="${EXECUTOR_CHECKPOINT_ROOT:-${AGENT0_EXECUTOR_CKPT_BASE}}"
export AGENT0_HF_CACHE_ROOT="${AGENT0_HF_CACHE_ROOT:-${MEDZERO_ARTIFACT_ROOT}/huggingface}"
export STORAGE_PATH="${STORAGE_PATH:-${MEDZERO_ARTIFACT_ROOT}/data}"

export KG_CSV_PATH="${KG_CSV_PATH:-${MEDZERO_ROOT}/storage/kg/kg.csv}"
export KG_EXTRA_CSV_PATH="${KG_EXTRA_CSV_PATH:-${MEDZERO_ROOT}/storage/kg_generated/generated_triplets.csv}"

unset _MEDZERO_PATHS_DIR
