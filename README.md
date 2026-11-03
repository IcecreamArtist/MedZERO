# MedZERO

MedZERO co-evolves two agents from a base language model:

- **Examiner Agent** proposes medical questions and candidate knowledge-graph triplets.
- **Reasoner Agent** answers those questions with tools, then updates its parameters.

The Reasoner can call **Web** search (Tavily) and **KG search** over a base medical graph plus triplets accumulated during training. Triplet persistence has four settings:

| Setting | What is kept |
|---|---|
| No persistence | No new triplets |
| Persist all | Every admissible triplet |
| Frontier band | Triplets in the frontier score band |
| Size-matched random | A random sample the same size as the frontier band |

The training stack is built on [Agent0](https://github.com/aiming-lab/Agent0), [VeRL](https://github.com/volcengine/verl), and [VeRL-Tool](https://github.com/TIGER-AI-Lab/verl-tool). Examiner code is in `examiner_train/`. Reasoner code is in `reasoner_train/`.

## Environment

Two conda environments:

```bash
conda env create -f examiner_train/examiner_environment.yml
conda env create -f reasoner_train/reasoner_environment.yml
```

That creates `medzero-examiner` (Examiner) and `medzero-reasoner` (Reasoner).

```bash
cp .env.example .env
# export the variables in .env, or fill them in your shell
source scripts/medzero_env.sh
```

Secrets are environment variables only: `HF_TOKEN`, `WANDB_API_KEY`, and `TAVILY_API_KEY`. Do not commit key files.

## Knowledge graph

Place the base medical graph CSV at `storage/kg/kg.csv` (PrimeKG or the same schema: head, relation, tail). The file is not shipped in this repository.

```bash
export KG_CSV_PATH="${MEDZERO_ROOT}/storage/kg/kg.csv"
```

Generated triplets are written under `storage/kg_generated/` or under the experiment directory when `--isolate_kg_to_experiment` is set. An optional FAISS index can be supplied with `KG_FAISS_DIR`.

## Train

From the repository root, with both conda environments on `PATH`:

```bash
source scripts/medzero_env.sh

bash scripts/medzero_pipeline.sh \
  --experiment_name medzero_run \
  --base_examiner_model Qwen/Qwen3-4B-Base \
  --base_reasoner_model Qwen/Qwen3-4B-Base \
  --num_iterations 3 \
  --gpus 0,1 \
  --vllm_gpu_ids 2,3 \
  --vllm_servers 5000,5001
```

`--base_examiner_model` is the initial Examiner. `--base_reasoner_model` is the initial Reasoner. Checkpoints and generated data go to `artifacts/` inside the clone. Override `STORAGE_PATH` or `MEDZERO_ARTIFACT_ROOT` if that disk is too small.

Useful switches:

```bash
bash scripts/medzero_pipeline.sh --list_presets

# KG search only (no Web)
bash scripts/medzero_pipeline.sh --experiment_name medzero_kg --preset exec_kg_only ...

# Frontier band is the default persistence mode
bash scripts/medzero_pipeline.sh --experiment_name medzero_frontier --triplet_admission_mode frontier ...
```

`--triplet_admission_mode` accepts `frontier`, `all`, `none`, or `random`.

## Evaluate

The pipeline runs the medical evaluation at the end. To evaluate a checkpoint directly:

```bash
source scripts/medzero_env.sh
export EVAL_TOOL_TYPES="tavily_search,kg_search"   # or kg_search

bash reasoner_train/examples/test/med_test_with_tools.sh \
  --experiment_name medzero_eval \
  --model_dir artifacts/reasoner/medzero_run_reasoner/medzero_run_reasoner_iter3/global_step_*/actor/huggingface \
  --gpu_ids 0
```

Benchmarks used by these scripts: MedBullets op4, MedBullets op5, MedXpertQA, MMLU-Pro (health), PubMedQA, and MedBrowseComp. The scripts download public Hugging Face splits and write predictions under `reasoner_train/outputs/`. Those outputs are gitignored.

## Layout

| Path | Role |
|---|---|
| `scripts/medzero_pipeline.sh` | Examiner, data curation, Reasoner, evaluation |
| `examiner_train/` | Examiner training, question generation, filtering |
| `reasoner_train/` | Reasoner training and tool-using evaluation |
| `reasoner_train/verl_tool/servers/tools/kg_search.py` | KG search |
| `reasoner_train/verl_tool/servers/tools/tavily_search.py` | Web search |

## Acknowledgements

The self-evolution loop and the RL trainers come from Agent0, VeRL, and VeRL-Tool. Those components remain under their own licenses (`reasoner_train/LICENSE` and the license files under `reasoner_train/verl/`).

```bibtex
@article{dang2026medzero,
  title={MedZERO: Self-Evolving Agents for Open-Ended Medical Reasoning Through Controlled Knowledge Accumulation},
  author={Dang, Xilin and Ruan, Weilin and Yang, Xue and Wang, Jinghao and Hu, Xiaowei and Li, Jinpeng and Heng, Pheng-Ann},
  journal={arXiv preprint arXiv:2610.08327},
  year={2026}
}
```

If you use MedZERO, please also cite the MedZERO paper, thank you!😄
