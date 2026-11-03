#!/usr/bin/env python3
"""One-shot: upload MedAgent0 pipeline hyperparameters to Weights & Biases."""
from __future__ import annotations

import json
import os
import sys


def main() -> int:
    raw = os.environ.get("WB_PIPELINE_CONFIG_JSON", "")
    if not raw.strip():
        print("WB_PIPELINE_CONFIG_JSON empty; skip wandb pipeline log", file=sys.stderr)
        return 0
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"Invalid WB_PIPELINE_CONFIG_JSON: {e}", file=sys.stderr)
        return 1

    try:
        import wandb
    except ImportError:
        print("wandb not installed in this env; skip pipeline config log", file=sys.stderr)
        return 0

    project = os.environ.get("WB_PIPELINE_PROJECT", "agent0_med_full_pipeline")
    run_name = os.environ.get("WB_PIPELINE_RUN_NAME", "pipeline")
    entity = os.environ.get("WANDB_ENTITY") or os.environ.get("HUGGINGFACENAME") or None
    notes = os.environ.get("WB_PIPELINE_NOTES", "")

    init_kw: dict = {
        "project": project,
        "name": run_name,
        "job_type": "med_pipeline_config",
        "config": config,
        "tags": [t for t in os.environ.get("WB_PIPELINE_TAGS", "med,MedAgent0").split(",") if t],
    }
    if entity:
        init_kw["entity"] = entity
    if notes:
        init_kw["notes"] = notes

    run = wandb.init(**init_kw)

    txt_path = os.environ.get("WB_PIPELINE_CONFIG_TXT")
    if txt_path and os.path.isfile(txt_path):
        art = wandb.Artifact("experiment_config_txt", type="config")
        art.add_file(txt_path, name="experiment_config.txt")
        run.log_artifact(art)

    run.finish()
    print(f"wandb: logged pipeline config to {project}/{run_name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
