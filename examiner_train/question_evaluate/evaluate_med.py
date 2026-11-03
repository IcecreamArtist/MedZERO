#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Medical multiple-choice question evaluation script (with chain-of-thought reasoning).

读取由 question_generate_med 生成的 JSON：
  { "question": "<clinical vignette + (A)-(J)>", "answer": "X", "score": 0 }

使用 vLLM 调用医疗 reasoner 模型，对每个问题采样多次答案（\\boxed{X}），
模型先进行 step-by-step 推理，再输出最终答案字母。
基于选项字母的一致性计算自洽得分，并写回 *_results.json。
"""

import argparse
import json
import os
import re
from collections import Counter

import vllm
from transformers import AutoTokenizer


parser = argparse.ArgumentParser(description="Evaluate medical MCQ questions using vLLM.")
parser.add_argument(
    "--model",
    type=str,
    default="Qwen/Qwen3-4B-Base",
    help="Path to the reasoner model (medical question solver).",
)
parser.add_argument(
    "--num_samples",
    type=int,
    default=9,
    help="Number of candidate answers to generate per question.",
)
parser.add_argument(
    "--suffix",
    type=str,
    default="0",
    help="Worker suffix for file naming, usually GPU index.",
)
parser.add_argument(
    "--save_name",
    type=str,
    required=True,
    help="Base experiment name, matched with question_generate_med outputs.",
)
parser.add_argument(
    "--gpu_utilization",
    type=float,
    default=0.85,
    help="GPU memory utilization for vLLM.",
)
parser.add_argument(
    "--seed",
    type=int,
    default=int(os.environ.get("MEDZERO_SEED", "1")),
    help="Base evaluation seed; worker suffix is added to it.",
)
parser.add_argument(
    "--num_options",
    type=int,
    default=int(os.environ.get("MED_NUM_OPTIONS", "10")),
    help="Valid option count for this experiment.",
)
args = parser.parse_args()
if not 2 <= args.num_options <= 10:
    parser.error("--num_options must be between 2 and 10")
VALID_LETTERS = "".join(chr(ord("A") + i) for i in range(args.num_options))
LAST_LETTER = VALID_LETTERS[-1]


STORAGE_PATH = os.getenv("STORAGE_PATH", "")
INPUT_FILE = f"{STORAGE_PATH}/generated_question/{args.save_name}_{args.suffix}.json"
OUTPUT_FILE = f"{STORAGE_PATH}/generated_question/{args.save_name}_{args.suffix}_results.json"


# ── 修改点 1：System Prompt 改为鼓励 step-by-step 推理 ──────────────────────
SYSTEM_PROMPT = (
    "You are an expert clinician and board-exam question solver.\n"
    f"You will be given a detailed clinical vignette followed by multiple-choice options (A) through ({LAST_LETTER}).\n"
    "Your task is to determine the single best option.\n"
    "Please reason through the clinical case step by step, considering the key findings, "
    "differential diagnoses, and relevant medical knowledge before arriving at your conclusion.\n"
    "After your reasoning, you MUST end your response with the final answer letter wrapped as "
    f"\\boxed{{X}}, where X is one of {', '.join(VALID_LETTERS)}.\n"
    "Example format: ... (your reasoning) ... Therefore, the answer is \\boxed{A}."
)


def extract_boxed_letter(text: str) -> str:
    """
    从文本中抽取最后一个合法的 \\boxed{X} 字母。
    使用最后一个匹配，是为了跳过推理过程中可能出现的中间 \\boxed{}，
    只取模型最终给出的答案。
    若不存在则返回空字符串。
    """
    matches = re.findall(rf"\\boxed\{{([{VALID_LETTERS}])\}}", text)
    if not matches:
        return ""
    return matches[-1]


print(f"[med-eval {args.suffix}] Loading data from: {INPUT_FILE}")
try:
    with open(INPUT_FILE, "r") as f:
        data = json.load(f)
    # 评估后不再需要原始文件，直接删除以节省空间
    os.remove(INPUT_FILE)
except FileNotFoundError:
    print(f"[med-eval {args.suffix}] ERROR: Input file not found. Exiting.")
    exit(0)

# 只处理 score == 0 的新题目
items = [item for item in data if item.get("score", 0) == 0]
if not items:
    print(f"[med-eval {args.suffix}] No questions with score == 0. Exiting.")
    with open(OUTPUT_FILE, "w") as f:
        json.dump([], f)
    exit(0)

questions = [it.get("question", "") for it in items]
gold_letters = [it.get("answer", "") for it in items]
print(f"[med-eval {args.suffix}] Found {len(questions)} questions to evaluate.")

print(f"[med-eval {args.suffix}] Initializing vLLM with model: {args.model}")
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = vllm.LLM(
    model=args.model,
    tokenizer=args.model,
    gpu_memory_utilization=args.gpu_utilization,
    seed=args.seed + int(args.suffix),
)

# ── 修改点 2：生成参数调整为适合长链式推理的配置 ─────────────────────────────
sampling_params = vllm.SamplingParams(
    max_tokens=4096,       # 原为 128，需要足够空间容纳推理过程
    temperature=1.0,       # 原为 0.4，提高多样性以增强自洽评分的区分度
    top_p=1.0,             # 原为 0.9
    top_k=40,              # 新增，与 evaluate.py 保持一致
    n=args.num_samples,
    stop_token_ids=[tokenizer.eos_token_id],
)

# 构造对话并编码为 prompts
chats = [
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": q},
    ]
    for q in questions
]

if tokenizer.chat_template:
    prompts = [
        tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=True,
        )
        for chat in chats
    ]
else:
    prompts = [
        "system: " + chat[0]["content"] + "\n" + "user: " + chat[1]["content"]
        for chat in chats
    ]

print(
    f"[med-eval {args.suffix}] Generating {args.num_samples} samples per question "
    f"for {len(prompts)} questions..."
)
responses = model.generate(prompts, sampling_params=sampling_params, use_tqdm=True)
print(f"[med-eval {args.suffix}] Generation finished, start grading...")


results_all = []
for idx, (resp, q, gt_letter) in enumerate(zip(responses, questions, gold_letters)):
    try:
        source_item = items[idx]
        source_metadata = {
            key: source_item[key]
            for key in (
                "triplets",
                "num_options",
                "valid_option_format",
                "valid_triplet_count",
            )
            if key in source_item
        }
        candidate_letters = []
        raw_outputs = []
        for out in resp.outputs:
            text = out.text.strip()
            raw_outputs.append(text)
            letter = extract_boxed_letter(text)
            if letter:
                candidate_letters.append(letter)

        if not candidate_letters:
            # 无法解析出任何字母，记为低分并保留原始输出供调试
            results_all.append(
                {
                    "question": q,
                    "answer": "",
                    "score": 0.0,
                    "results": raw_outputs,
                    "golden_answer": gt_letter,
                    **source_metadata,
                }
            )
            continue

        counts = Counter(candidate_letters)
        majority_letter, majority_count = counts.most_common(1)[0]
        score = majority_count / len(candidate_letters)

        results_all.append(
            {
                "question": q,
                "answer": majority_letter,
                "score": score,
                "results": candidate_letters,   # 保存字母列表，便于分析分布
                "raw_outputs": raw_outputs,      # 新增：保存完整推理文本，便于调试
                "golden_answer": gt_letter,
                **source_metadata,
            }
        )
    except Exception as e:
        print(f"[med-eval {args.suffix}] ERROR processing item {idx}: {e}")
        continue

print(
    f"[med-eval {args.suffix}] Processed {len(results_all)} questions. "
    f"Saving results to: {OUTPUT_FILE}"
)
with open(OUTPUT_FILE, "w") as f:
    json.dump(results_all, f, indent=4, ensure_ascii=False)

print(f"[med-eval {args.suffix}] Done.")