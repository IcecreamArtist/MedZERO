import re
import json
import argparse
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


# -------------------------
# MedMCQA adapter (same mapping)
# -------------------------
MEDMCQA_COP2LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
MEDMCQA_OPTIONS_FIELDS = [("A", "opa"), ("B", "opb"), ("C", "opc"), ("D", "opd")]


def build_prompt_mcq(question: str, options_dict: Dict[str, str]) -> str:
    order = ["A", "B", "C", "D"]
    opt_lines = [f"{k}. {options_dict.get(k,'').strip()}" for k in order]
    return (
        "Answer the following multiple-choice medical question. "
        "Output ONLY the final answer choice letter (A/B/C/D). Do NOT provide any explanation.\n\n"
        f"Question: {question.strip()}\n"
        "Options:\n" + "\n".join(opt_lines) + "\n\n"
        "Answer: "
    )


def adapter_medmcqa(ex: Dict[str, Any]) -> Tuple[str, str, Dict[str, str]]:
    q = ex.get("question", None)
    if not isinstance(q, str):
        raise KeyError(f"'question' missing/not str. keys={list(ex.keys())}")

    options_dict: Dict[str, str] = {}
    for letter, field in MEDMCQA_OPTIONS_FIELDS:
        v = ex.get(field, None)
        if isinstance(v, str):
            options_dict[letter] = v.strip()
        else:
            options_dict[letter] = "" if v is None else str(v).strip()

    cop = ex.get("cop", None)
    gold_letter = ""
    if isinstance(cop, int):
        gold_letter = MEDMCQA_COP2LETTER.get(cop, "")
    elif isinstance(cop, str) and cop.strip().isdigit():
        gold_letter = MEDMCQA_COP2LETTER.get(int(cop.strip()), "")
    else:
        gold_letter = ""

    prompt = build_prompt_mcq(q, options_dict)
    return prompt, gold_letter, options_dict


# -------------------------
# Tokenizer / generation helpers
# -------------------------
def ensure_left_padding(tok):
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token


@torch.inference_mode()
def generate_batch(model, tok, prompts: List[str], max_new_tokens: int) -> Tuple[List[str], Dict[str, Any]]:
    """
    Returns:
      outs: decoded completions
      dbg: debug info about prompt lengths and slicing
    """
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}

    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )

    prompt_lens = enc["attention_mask"].sum(dim=1).tolist()

    outs = []
    for i in range(len(prompts)):
        pl = int(prompt_lens[i])
        resp_ids = gen[i][pl:]
        outs.append(tok.decode(resp_ids, skip_special_tokens=True))

    dbg = {
        "batch_prompt_lens": prompt_lens,
        "batch_padded_len": int(enc["input_ids"].shape[1]),
        "max_new_tokens": max_new_tokens,
    }
    return outs, dbg


# -------------------------
# Parser: anchor on "Answer:"
# -------------------------
# Prefer: last "Answer: X" in output (robust to prompt-echo / repeated blocks)
ANSWER_ANCHOR = re.compile(
    r"(?:^|\n)\s*answer\s*[:：\-]\s*[\(\[\{]?\s*([A-D])\s*[\)\]\}]?\s*(?:[\.\,;!\?]|\s|$)",
    re.IGNORECASE,
)

# Fallback: last standalone A-D token
ANY_CHOICE = re.compile(r"\b([A-D])\b", re.IGNORECASE)


def parse_by_answer_anchor(out: str) -> Optional[str]:
    """
    Preferred:
      - Take the LAST occurrence of 'Answer: X'
    Fallback:
      - Take the LAST standalone A-D in the whole text
    """
    if not out:
        return None

    text = out.strip()

    hits = ANSWER_ANCHOR.findall(text)
    if hits:
        return hits[-1].upper()

    matches = ANY_CHOICE.findall(text)
    if matches:
        return matches[-1].upper()

    return None


# -------------------------
# Main diagnostics
# -------------------------
def accuracy(preds: List[Optional[str]], golds: List[str]) -> float:
    c = 0
    t = 0
    for p, g in zip(preds, golds):
        if g in ["A", "B", "C", "D"]:
            t += 1
            if p == g:
                c += 1
    return (c / t) if t else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, default=None, help="If set, run model inference; else only dataset checks")
    ap.add_argument("--split", type=str, default="validation")
    ap.add_argument("--subset", type=str, default="default")
    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_report", type=str, default="medmcqa_debug_report.json")
    ap.add_argument("--print_n", type=int, default=10, help="How many examples to print for inspection")
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    print(f"Loading dataset openlifescienceai/medmcqa ({args.subset}) split={args.split}")
    ds = load_dataset("openlifescienceai/medmcqa", args.subset, split=args.split)

    n = min(args.max_samples, len(ds)) if args.max_samples > 0 else len(ds)
    ds = ds.select(range(n))
    print(f"Using {len(ds)} samples")

    # ---- dataset checks
    cop_types = Counter()
    cop_vals = Counter()
    golds = []
    empty_opts = Counter()
    opt_len_stats = defaultdict(list)

    prompts = []
    options_list = []
    examples = [ds[i] for i in range(len(ds))]

    for ex in examples:
        prompt, gold, options_dict = adapter_medmcqa(ex)
        prompts.append(prompt)
        golds.append(gold)
        options_list.append(options_dict)

        cop = ex.get("cop", None)
        cop_types[type(cop).__name__] += 1
        cop_vals[str(cop)] += 1

        for k in ["A", "B", "C", "D"]:
            v = options_dict.get(k, "")
            if not v:
                empty_opts[k] += 1
            opt_len_stats[k].append(len(v))

    gold_dist = Counter(golds)

    report = {
        "dataset": {
            "num_samples": len(ds),
            "cop_types": dict(cop_types),
            "cop_value_top20": cop_vals.most_common(20),
            "gold_dist": dict(gold_dist),
            "empty_option_counts": dict(empty_opts),
            "option_length_summary": {
                k: {
                    "min": min(opt_len_stats[k]) if opt_len_stats[k] else None,
                    "max": max(opt_len_stats[k]) if opt_len_stats[k] else None,
                    "avg": (sum(opt_len_stats[k]) / len(opt_len_stats[k])) if opt_len_stats[k] else None,
                }
                for k in ["A", "B", "C", "D"]
            },
        },
        "inference": None,
    }

    # Print some prompts/options/golds
    print("\n" + "=" * 80)
    print("SAMPLE PROMPTS (inspect options + gold)")
    print("=" * 80)
    for i in range(min(args.print_n, len(ds))):
        ex = examples[i]
        prompt, gold, options_dict = adapter_medmcqa(ex)
        print(
            f"\n--- idx={i} id={ex.get('id', None)} gold={gold} cop={ex.get('cop', None)} choice_type={ex.get('choice_type', None)}"
        )
        for k in ["A", "B", "C", "D"]:
            val = options_dict.get(k, "")
            preview = val[:180].replace("\n", " ")
            print(f"{k}: {preview}")
        print("PROMPT TAIL:\n" + prompt[-400:])

    # If no model, stop here
    if not args.model_dir:
        print("\nNo --model_dir provided; wrote dataset-only report.")
        with open(args.out_report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Report saved to {args.out_report}")
        return

    # ---- run inference
    print("\nLoading model:", args.model_dir)
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, use_fast=True)
    ensure_left_padding(tok)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()

    raw_outs: List[str] = []
    dbg_batches = []
    for start in range(0, len(prompts), args.batch_size):
        bp = prompts[start : start + args.batch_size]
        outs, dbg = generate_batch(model, tok, bp, max_new_tokens=args.max_new_tokens)
        raw_outs.extend(outs)
        dbg_batches.append(dbg)

    preds = [parse_by_answer_anchor(o) for o in raw_outs]
    acc = accuracy(preds, golds)
    parse_fail = sum(1 for p in preds if p is None)
    pred_dist = Counter([p if p is not None else "None" for p in preds])

    # Print some outputs for manual inspection
    print("\n" + "=" * 80)
    print("MODEL OUTPUT INSPECTION")
    print("=" * 80)
    for i in range(min(args.print_n, len(ds))):
        print(f"\n--- idx={i} gold={golds[i]} pred={preds[i]}")
        print("RAW OUTPUT:", repr(raw_outs[i][:300]))

    report["inference"] = {
        "max_new_tokens": args.max_new_tokens,
        "batch_debug_first3": dbg_batches[:3],
        "answer_anchor": {
            "accuracy": acc,
            "parse_fail_count": parse_fail,
            "pred_dist": pred_dist.most_common(),
            "pattern": ANSWER_ANCHOR.pattern,
        },
        "examples": [
            {
                "idx": i,
                "id": examples[i].get("id", None),
                "gold": golds[i],
                "cop": examples[i].get("cop", None),
                "choice_type": examples[i].get("choice_type", None),
                "pred": preds[i],
                "raw_output": raw_outs[i],
                "prompt_tail": prompts[i][-400:],
            }
            for i in range(min(50, len(ds)))
        ],
    }

    with open(args.out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to {args.out_report}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Gold dist: {Counter(golds)}")
    print(f"Acc={acc:.4f} parse_fail={parse_fail}/{len(ds)} pred_dist={pred_dist}")

    print("\nWhat to look for:")
    print("- If parse_fail is ~0 but acc is low -> model/prompt/gold mapping issue.")
    print("- If acc is ~loose_last before -> you fixed the strict parser problem.")
    print("- If outputs often contain full prompt -> consider stronger decoding constraints/stopping.")


if __name__ == "__main__":
    main()