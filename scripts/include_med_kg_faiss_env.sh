#!/usr/bin/env bash
# shellcheck shell=bash
# =============================================================================
# Med KG FAISS 环境变量（由调用方先 export AGENT0_ROOT 再 source 本文件）
# =============================================================================
#
# 离线构建主索引（训练前执行一次，依赖 faiss-cpu + sentence-transformers）:
#   cd executor_train && python scripts/build_kg_faiss_index.py \
#     --output-dir "${AGENT0_ROOT}/storage/kg_faiss/med" \
#     --kg-csv "${KG_CSV_PATH:-...}" [--kg-extra-csv ...]
#
# 默认索引目录: ${AGENT0_ROOT}/storage/kg_faiss/med
#   若未设置 KG_FAISS_DIR 且该目录下存在 kg.faiss 与 kg_corpus.pkl，则自动 export KG_FAISS_DIR。
#
# 若主索引构建时已合并 KG_EXTRA_CSV_PATH，可设 KG_FAISS_INCREMENTAL_MERGE=0 避免运行时
# 再对同一份 extra 做增量 embed；或使用 KG_FAISS_INCREMENTAL_CSV 指向「仅增长」的小文件。
#
# 可手动覆盖: KG_FAISS_DIR, KG_FAISS_DEVICE (默认 cpu，省 GPU), KG_FAISS_MODEL,
#   KG_FAISS_FAST_LOAD=1（默认；直接使用 corpus，避免把 810 万行 PrimeKG 再加载成 Python dict）,
#   KG_FAISS_INCREMENTAL_MERGE, KG_FAISS_INCREMENTAL_CSV, KG_FAISS_DISABLE=1 强制走 CSV lexical
# =============================================================================

if [[ -z "${AGENT0_ROOT:-}" ]]; then
  echo "[include_med_kg_faiss_env] WARN: AGENT0_ROOT unset; skip FAISS env setup." >&2
  return 0 2>/dev/null || exit 0
fi

_KG_FAISS_DEFAULT_DIR="${AGENT0_ROOT}/storage/kg_faiss/med"

if [[ -z "${KG_FAISS_DIR:-}" ]]; then
  if [[ -f "${_KG_FAISS_DEFAULT_DIR}/kg.faiss" && -f "${_KG_FAISS_DEFAULT_DIR}/kg_corpus.pkl" ]]; then
    export KG_FAISS_DIR="${_KG_FAISS_DEFAULT_DIR}"
  fi
fi

# 仅在启用 FAISS 目录时给编码器默认设备（可被环境覆盖）
if [[ -n "${KG_FAISS_DIR:-}" ]]; then
  export KG_FAISS_DEVICE="${KG_FAISS_DEVICE:-cpu}"
  export KG_FAISS_FAST_LOAD="${KG_FAISS_FAST_LOAD:-1}"
fi

unset _KG_FAISS_DEFAULT_DIR
