#!/usr/bin/env bash
# shellcheck shell=bash
# Weights & Biases uses the WANDB_API_KEY environment variable.
# Do not store that key in the repository.
if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "[wandb] WANDB_API_KEY is unset. Export it before training if you want W&B logging." >&2
fi
return 0 2>/dev/null || exit 0
