import re
import json
import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM

# Accept A-J for generic MCQ tasks
CHOICE_RE = re.compile(r"\b([A-J])\b", flags=re.IGNORECASE)

# Anchor on "Answer:" line (robust to prompt-echo)
ANSWER_LINE_RE = re.compile(r"(?:^|\n)\s*answer\s*[:：\-]\s*(.+?)\s*(?=$|\n)", re.IGNORECASE)

HF_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")


def ensure_left_padding(tok):
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token


def _norm_for_match(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def extract_choice_letter_anchored(raw_output: str, options_dict: Dict[str, str]) -> Optional[str]:
    """
    Robust MCQ extraction (A-J), enabled for ALL MCQ tasks.

    Priority:
      1) LAST "Answer: <LETTER>" in the output (handles prompt-echo / repeated blocks)
      2) If answer line contains option content, map it back to a letter via option text
      3) Fallback: LAST standalone A-J anywhere in output
    """
    if not raw_output:
        return None
    text = raw_output.strip()

    # 1) Prefer last "Answer:" line
    answer_lines = ANSWER_LINE_RE.findall(text)
    if answer_lines:
        ans = answer_lines[-1].strip()

        # 1a) If the answer line has a letter, take last one in that line
        letters = CHOICE_RE.findall(ans)
        if letters:
            return letters[-1].upper()

        # 2) Map answer content back to choice by matching option strings
        ans_n = _norm_for_match(ans)

        # exact normalized match
        for k, v in options_dict.items():
            k_u = str(k).strip().upper()
            if k_u in "ABCDEFGHIJ" and _norm_for_match(v) == ans_n:
                return k_u

        # lightweight substring/prefix match
        for k, v in options_dict.items():
            k_u = str(k).strip().upper()
            if k_u not in "ABCDEFGHIJ":
                continue
            v_n = _norm_for_match(v)
            if ans_n and (v_n.startswith(ans_n) or ans_n.startswith(v_n) or ans_n in v_n):
                return k_u

    # 3) Fallback: last standalone letter anywhere
    letters_anywhere = CHOICE_RE.findall(text)
    if letters_anywhere:
        return letters_anywhere[-1].upper()

    return None


def build_prompt_mcq(question: str, options_dict: Dict[str, str], context: Optional[str] = None) -> str:
    """
    Build English prompt for multiple-choice question.
    """
    order = [k for k in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"] if k in options_dict]
    if not order:
        order = sorted(list(options_dict.keys()))
    opt_lines = [f"{k}. {str(options_dict[k]).strip()}" for k in order]

    ctx_block = ""
    if context and context.strip():
        ctx_block = f"Context:\n{context.strip()}\n\n"

    return (
        "Answer the following multiple-choice question. "
        "Output ONLY the final answer choice letter (A/B/C/D/etc.). Do NOT provide any explanation.\n\n"
        f"{ctx_block}"
        f"Question: {question.strip()}\n"
        "Options:\n" + "\n".join(opt_lines) + "\n\n"
        "Answer: "
    )

def _is_existing_local_dir(p: str) -> bool:
    try:
        return Path(p).expanduser().resolve().is_dir()
    except Exception:
        return False


def _prompt_yes_no(msg: str, default_no: bool = True) -> bool:
    """
    Minimal interactive prompt.
    - default_no=True: empty input treated as "no"
    """
    suffix = " [y/N] " if default_no else " [Y/n] "
    try:
        ans = input(msg + suffix).strip().lower()
    except EOFError:
        return False
    if ans in ("y", "yes"):
        return True
    if ans in ("n", "no"):
        return False
    if ans == "":
        return (not default_no)
    return False


def resolve_model_dir(
    model_dir_arg: str,
    hf_local_root: str,
    assume_yes: bool,
) -> str:
    """
    Accept either:
    - Local directory path
    - HuggingFace model repo id, e.g. "Qwen/Qwen3-4B-Base"

    If repo id is given and not present locally, optionally download snapshot to:
      <hf_local_root>/<repo_id>   (creates nested dirs, e.g. .../huggingface/Qwen/Qwen3-4B-Base)
    """
    if _is_existing_local_dir(model_dir_arg):
        return str(Path(model_dir_arg).expanduser().resolve())

    if not HF_MODEL_ID_RE.match(model_dir_arg.strip()):
        raise FileNotFoundError(
            f"--model_dir '{model_dir_arg}' 不是已存在的本地目录，也不像 HuggingFace 模型ID（形如 org/name）。"
        )

    repo_id = model_dir_arg.strip()
    root = Path(hf_local_root).expanduser().resolve()
    local_dir = root / repo_id  # keep org/name nesting
    if local_dir.is_dir():
        return str(local_dir)

    root.mkdir(parents=True, exist_ok=True)

    if not assume_yes:
        ok = _prompt_yes_no(
            f"检测到 --model_dir 是 HuggingFace 模型ID 且本地未找到：{repo_id}\n"
            f"是否下载到本地目录：{local_dir} ?"
        )
        if not ok:
            print("用户取消下载，退出评测。", file=sys.stderr)
            raise SystemExit(2)

    print(f"Downloading model snapshot: {repo_id} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    return str(local_dir)


@torch.inference_mode()
def generate_batch(model, tok, prompts: List[str], max_new_tokens: int) -> List[str]:
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}

    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )

    # For left padding, each sample has different true prompt length.
    prompt_lens = enc["attention_mask"].sum(dim=1).tolist()

    outs = []
    for i in range(len(prompts)):
        pl = int(prompt_lens[i])
        resp_ids = gen[i][pl:]
        outs.append(tok.decode(resp_ids, skip_special_tokens=True).strip())
    return outs


# ============================================================
# Adapters: ALL return unified structure (prompt, gold, options)
# ============================================================

# -------------------------
# Adapter: GBaker/MedQA-USMLE-4-options
# -------------------------
def adapter_medqa_gbaker(ex: Dict[str, Any]) -> Tuple[str, str, Dict[str, str]]:
    question = ex.get("question", None)
    options = ex.get("options", None)
    answer_idx = ex.get("answer_idx", None)

    if not isinstance(question, str):
        raise KeyError(f"medqa_gbaker: 'question' missing or not string. keys={list(ex.keys())}")
    if not isinstance(options, dict):
        raise KeyError(f"medqa_gbaker: 'options' missing or not dict. keys={list(ex.keys())}")

    options_dict = {str(k).strip().upper(): str(v).strip() for k, v in options.items()}

    gold_letter = ""
    if isinstance(answer_idx, str):
        gold_letter = answer_idx.strip().upper()

    prompt = build_prompt_mcq(question, options_dict)
    return prompt, gold_letter, options_dict


# -------------------------
# Adapter: qiaojin/PubMedQA (pqa_labeled)
# -------------------------
PUBMEDQA_OPTIONS = {"A": "yes", "B": "no", "C": "maybe"}
PUBMEDQA_LABEL2LETTER = {"yes": "A", "no": "B", "maybe": "C"}


def _format_pubmedqa_context(ctx: Any, max_paragraphs: Optional[int] = None) -> str:
    if not isinstance(ctx, dict):
        return ""
    contexts = ctx.get("contexts", [])
    labels = ctx.get("labels", [])

    if not isinstance(contexts, list):
        return ""
    if not isinstance(labels, list):
        labels = []

    n = len(contexts)
    if max_paragraphs is not None:
        n = min(n, max_paragraphs)

    parts = []
    for i in range(n):
        para = str(contexts[i]).strip()
        if not para:
            continue
        lab = str(labels[i]).strip() if i < len(labels) else ""
        parts.append(f"[{lab}] {para}" if lab else para)
    return "\n".join(parts)


def adapter_pubmedqa_pqa_labeled(ex: Dict[str, Any]) -> Tuple[str, str, Dict[str, str]]:
    question = ex.get("question", None)
    if not isinstance(question, str):
        raise KeyError(f"pubmedqa: 'question' missing or not string. keys={list(ex.keys())}")

    ctx = _format_pubmedqa_context(ex.get("context", None), max_paragraphs=None)

    fd = ex.get("final_decision", None)
    gold_letter = ""
    if isinstance(fd, str):
        gold_letter = PUBMEDQA_LABEL2LETTER.get(fd.strip().lower(), "")

    prompt = build_prompt_mcq(question=question, options_dict=PUBMEDQA_OPTIONS, context=ctx)
    return prompt, gold_letter, dict(PUBMEDQA_OPTIONS)


# -------------------------
# Adapter: TsinghuaC3I/MedXpertQA (Text subset)
# -------------------------
def adapter_medxpertqa_text(ex: Dict[str, Any]) -> Tuple[str, str, Dict[str, str]]:
    question = ex.get("question", None)
    options = ex.get("options", None)
    label = ex.get("label", None)

    if not isinstance(question, str):
        raise KeyError(f"medxpertqa_text: 'question' missing or not string. keys={list(ex.keys())}")
    if not isinstance(options, dict):
        raise KeyError(f"medxpertqa_text: 'options' missing or not dict. keys={list(ex.keys())}")

    options_dict = {str(k).strip().upper(): str(v).strip() for k, v in options.items()}

    gold_letter = ""
    if isinstance(label, str):
        gold_letter = label.strip().upper()

    prompt = build_prompt_mcq(question=question, options_dict=options_dict, context=None)
    return prompt, gold_letter, options_dict


# -------------------------
# Adapter: openlifescienceai/medmcqa
# -------------------------
MEDMCQA_COP2LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
MEDMCQA_OPTIONS_FIELDS = [("A", "opa"), ("B", "opb"), ("C", "opc"), ("D", "opd")]


def adapter_medmcqa_openlifescienceai(ex: Dict[str, Any]) -> Tuple[str, str, Dict[str, str]]:
    q = ex.get("question", None)
    if not isinstance(q, str):
        raise KeyError(f"medmcqa: 'question' missing or not string. keys={list(ex.keys())}")

    options_dict: Dict[str, str] = {}
    for letter, field in MEDMCQA_OPTIONS_FIELDS:
        v = ex.get(field, None)
        options_dict[letter] = v.strip() if isinstance(v, str) else ("" if v is None else str(v).strip())

    cop = ex.get("cop", None)
    gold_letter = ""
    if isinstance(cop, int):
        gold_letter = MEDMCQA_COP2LETTER.get(cop, "")
    elif isinstance(cop, str) and cop.strip().isdigit():
        gold_letter = MEDMCQA_COP2LETTER.get(int(cop.strip()), "")
    else:
        gold_letter = ""

    prompt = build_prompt_mcq(question=q, options_dict=options_dict, context=None)
    return prompt, gold_letter, options_dict


# -------------------------
# Adapter: TIGER-Lab/MMLU-Pro (default)
# Fields from provided viewer content:
#   question: string
#   options: list (len 3-10, but usually 10)
#   answer: string (A-J)
#   answer_index: int64 (0-9)
#   category: string
# -------------------------
def adapter_mmlu_pro(ex: Dict[str, Any]) -> Tuple[str, str, Dict[str, str]]:
    q = ex.get("question", None)
    opts = ex.get("options", None)
    ans = ex.get("answer", None)

    if not isinstance(q, str):
        raise KeyError(f"mmlu_pro: 'question' missing or not string. keys={list(ex.keys())}")
    if not isinstance(opts, list):
        raise KeyError(f"mmlu_pro: 'options' missing or not list. keys={list(ex.keys())}")

    letters = list("ABCDEFGHIJ")
    options_dict: Dict[str, str] = {}
    for i, opt in enumerate(opts):
        if i >= len(letters):
            break
        options_dict[letters[i]] = str(opt).strip()

    gold_letter = ans.strip().upper() if isinstance(ans, str) else ""
    prompt = build_prompt_mcq(question=q, options_dict=options_dict, context=None)
    return prompt, gold_letter, options_dict

def adapter_medbullets(ex: Dict[str, Any]) -> Tuple[str, str, Dict[str, str]]:
    """
    Adapter for mkieffer/Medbullets
    Splits:
      - op4_test: nominally 4 options (A-D), sometimes may include "E": "" placeholder
      - op5_test: 5 options (A-E)
    Fields:
      question: str
      options: dict {A:..., B:..., C:..., D:..., (E:...)}
      answer: str (A-E)
    """
    q = ex.get("question", None)
    opts = ex.get("options", None)
    ans = ex.get("answer", None)

    if not isinstance(q, str):
        raise KeyError(f"medbullets: 'question' missing or not string. keys={list(ex.keys())}")
    if not isinstance(opts, dict):
        raise KeyError(f"medbullets: 'options' missing or not dict. keys={list(ex.keys())}")

    # Normalize options, drop empty strings / None, and keep only A-J keys
    options_dict: Dict[str, str] = {}
    for k, v in opts.items():
        kk = str(k).strip().upper()
        if kk not in list("ABCDEFGHIJ"):
            continue
        vv = "" if v is None else str(v).strip()
        if vv == "":
            continue
        options_dict[kk] = vv

    gold_letter = ans.strip().upper() if isinstance(ans, str) else ""

    prompt = build_prompt_mcq(question=q, options_dict=options_dict, context=None)
    return prompt, gold_letter, options_dict

TASKS = {
    "medqa_gbaker": {
        "hf_path": "GBaker/MedQA-USMLE-4-options",
        "hf_name": "default",
        "adapter": adapter_medqa_gbaker,
        "pred_type": "mcq",
        "max_new_tokens": 256,
    },
    "pubmedqa_pqa_labeled": {
        "hf_path": "qiaojin/PubMedQA",
        "hf_name": "pqa_labeled",
        "adapter": adapter_pubmedqa_pqa_labeled,
        "pred_type": "mcq",
        "max_new_tokens": 256,
    },
    "medxpertqa_text": {
        "hf_path": "TsinghuaC3I/MedXpertQA",
        "hf_name": "Text",
        "adapter": adapter_medxpertqa_text,
        "pred_type": "mcq",
        "max_new_tokens": 256,
    },
    "medmcqa_openlifescienceai": {
        "hf_path": "openlifescienceai/medmcqa",
        "hf_name": "default",
        "adapter": adapter_medmcqa_openlifescienceai,
        "pred_type": "mcq",
        "max_new_tokens": 256,
    },

    "mmlu_pro_health": {
        "hf_path": "TIGER-Lab/MMLU-Pro",
        "hf_name": "default",
        "adapter": adapter_mmlu_pro,
        "pred_type": "mcq",
        "max_new_tokens": 256,
        "hf_filter": {"field": "category", "value": "health"},
    },
    "mmlu_pro_biology": {
        "hf_path": "TIGER-Lab/MMLU-Pro",
        "hf_name": "default",
        "adapter": adapter_mmlu_pro,
        "pred_type": "mcq",
        "max_new_tokens": 256,
        "hf_filter": {"field": "category", "value": "biology"},
    },
    "medbullets_op4_test": {
        "hf_path": "mkieffer/Medbullets",
        "hf_name": "default",
        "adapter": adapter_medbullets,
        "pred_type": "mcq",
        "max_new_tokens": 256,
        # split is op4_test (passed via --split)
    },
    "medbullets_op5_test": {
        "hf_path": "mkieffer/Medbullets",
        "hf_name": "default",
        "adapter": adapter_medbullets,
        "pred_type": "mcq",
        "max_new_tokens": 256,
        # split is op5_test (passed via --split)
    }
}


def apply_dataset_filter(ds, filt: Optional[Dict[str, str]]):
    """
    filt example: {"field": "category", "value": "health"}
    """
    if not filt:
        return ds
    field = filt.get("field", None)
    value = filt.get("value", None)
    if not field:
        return ds

    def _keep(ex):
        v = ex.get(field, None)
        if v is None:
            return False
        return str(v).strip() == str(value).strip()

    return ds.filter(_keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Local path to model directory OR HuggingFace model id (e.g., Qwen/Qwen3-4B-Base)",
    )
    ap.add_argument(
        "--hf_local_root",
        type=str,
        default=str(Path(__file__).resolve().parents[3] / "artifacts" / "huggingface"),
        help="If --model_dir is a HuggingFace model id, download snapshot under this root (default: repo-specific hf folder)",
    )
    ap.add_argument(
        "--yes",
        action="store_true",
        help="If --model_dir is a HuggingFace model id, auto-confirm download without prompting",
    )
    ap.add_argument("--task", type=str, required=True, choices=list(TASKS.keys()), help="Task name")
    ap.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    ap.add_argument("--out_jsonl", type=str, required=True, help="Output JSONL file path")
    ap.add_argument("--batch_size", type=int, default=4, help="Batch size for inference")
    ap.add_argument("--max_new_tokens", type=int, default=None, help="Maximum new tokens to generate")
    ap.add_argument("--max_samples", type=int, default=-1, help="Maximum number of samples (-1 for all)")
    args = ap.parse_args()

    spec = TASKS[args.task]
    ds_path = spec["hf_path"]
    ds_name = spec["hf_name"]

    # Load dataset
    print(f"Loading dataset: {ds_path} ({ds_name}), split: {args.split}")
    ds = load_dataset(ds_path, ds_name, split=args.split)
    print(f"Total samples in dataset (before filter): {len(ds)}")

    # Optional per-task filter (e.g., MMLU-Pro category split)
    ds = apply_dataset_filter(ds, spec.get("hf_filter", None))
    print(f"Total samples in dataset (after filter):  {len(ds)}")

    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
        print(f"Limited to {len(ds)} samples")

    # Load model + tokenizer
    model_dir_resolved = resolve_model_dir(
        model_dir_arg=args.model_dir,
        hf_local_root=args.hf_local_root,
        assume_yes=bool(args.yes),
    )
    print(f"Loading model from: {model_dir_resolved}")
    tok = AutoTokenizer.from_pretrained(
        model_dir_resolved,
        trust_remote_code=True,
        use_fast=True,
    )
    ensure_left_padding(tok)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir_resolved,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()
    print("Model loaded successfully")

    adapter = spec["adapter"]
    max_new = args.max_new_tokens if args.max_new_tokens is not None else spec["max_new_tokens"]

    # Prepare prompts + gold + options (unified)
    print("Preparing prompts...")
    examples = [ds[i] for i in range(len(ds))]
    prompts: List[str] = []
    golds: List[str] = []
    options_list: List[Dict[str, str]] = []

    for ex in examples:
        p, g, opt = adapter(ex)
        prompts.append(p)
        golds.append(g)
        options_list.append(opt)

    # Run inference
    print(f"Running inference with batch_size={args.batch_size}, max_new_tokens={max_new}...")
    rows = []
    correct = 0
    total = 0

    for start in range(0, len(prompts), args.batch_size):
        bp = prompts[start : start + args.batch_size]
        be = examples[start : start + args.batch_size]
        bg = golds[start : start + args.batch_size]
        bo = options_list[start : start + args.batch_size]

        outs = generate_batch(model, tok, bp, max_new_tokens=max_new)

        for ex, prompt, out, gold, opt in zip(be, bp, outs, bg, bo):
            # ALWAYS use anchored extraction for MCQ tasks (unified behavior)
            pred = extract_choice_letter_anchored(out, opt)

            gold_norm = gold.strip().upper() if isinstance(gold, str) else ""
            countable = gold_norm in list("ABCDEFGHIJ")

            ok = (pred is not None) and countable and (pred == gold_norm)

            if countable:
                total += 1
                if ok:
                    correct += 1

            rows.append(
                {
                    "task": args.task,
                    "prompt": prompt,
                    "raw_output": out,
                    "pred": pred,
                    "gold": gold_norm if gold_norm else None,
                    "correct": bool(ok) if countable else None,
                    "original_example": ex,
                }
            )

        if (start // args.batch_size + 1) % 50 == 0:
            print(f"Processed {min(start + args.batch_size, len(prompts))}/{len(prompts)} samples")

    acc = (correct / total) if total > 0 else None
    summary = {
        "task": args.task,
        "model_dir": args.model_dir,
        "dataset_path": ds_path,
        "dataset_name": ds_name,
        "split": args.split,
        "num_samples": len(ds),
        "num_counted": total,
        "num_correct": correct,
        "accuracy": acc,
        "dataset_filter": spec.get("hf_filter", None),
    }

    # Write output
    print(f"Writing results to: {args.out_jsonl}")
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        f.write(json.dumps({"__summary__": summary}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()