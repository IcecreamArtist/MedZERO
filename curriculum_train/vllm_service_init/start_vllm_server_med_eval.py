#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Medical evaluation vLLM server for curriculum training.

This server receives a JSON file path via /hello?name=xxx.json.
Each JSON file contains a list of items:
    { "question": "<question text with options (A)-(J)>", "answer": "X" }

For each item, the server:
  - Asks an expert-level medical model (via vLLM) to answer the MCQ.
  - Extracts the predicted option letter from \\boxed{X}.
  - Compares it with the provided answer letter.
  - Outputs a score in [0, 1], currently 1.0 for exact match, else 0.0.

The results are written to a corresponding *_results.json file.
"""

import argparse
import json
import os
import re

from flask import Flask, jsonify, request
from tqdm import tqdm
from transformers import AutoTokenizer
import vllm


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=str, default="5100")
parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-4B-Base")
parser.add_argument(
    "--gpu_mem_util",
    type=float,
    default=0.15,
    help="The maximum GPU memory utilization fraction for vLLM.",
)
args = parser.parse_args()


print("[med-eval] Loading model...")
tokenizer = AutoTokenizer.from_pretrained(args.model_path)
model = vllm.LLM(
    model=args.model_path,
    tokenizer=args.model_path,
    gpu_memory_utilization=args.gpu_mem_util,
)

sampling_params = vllm.SamplingParams(
    max_tokens=128,
    temperature=0.2,
    top_p=0.9,
    n=1,
    stop_token_ids=[tokenizer.eos_token_id],
)

SYSTEM_PROMPT = (
    "You are an expert clinician and board-exam question solver.\n"
    "You will be given a detailed clinical vignette followed by multiple-choice options (A) through (J).\n"
    "Your task is to determine the single best option.\n"
    "You MUST respond ONLY with the final answer letter wrapped as \\boxed{X}, where X is one of A, B, C, D, E, F, G, H, I, J.\n"
    "Do not output explanations, reasoning steps, or any other text."
)


def extract_boxed_letter(text: str) -> str:
    """
    Extract a single letter A-J from \\boxed{X}.
    If multiple boxes appear, returns the last one.
    """
    matches = re.findall(r"\\boxed\{([A-J])\}", text)
    if not matches:
        return ""
    return matches[-1]


app = Flask(__name__)


@app.route("/hello", methods=["GET"])
def hello():
    """
    Entry point for curriculum_med_reward.
    Expects a query parameter `name` pointing to a JSON file,
    where each element has keys: question, answer.
    """
    name = request.args.get("name", "None")

    if not os.path.exists(name):
        return jsonify({"error": f"Input file {name} not found."}), 400

    with open(name, "r") as f:
        data = json.load(f)
    os.remove(name)

    questions = [item.get("question", "") for item in data]
    gt_answers = [item.get("answer", "") for item in data]

    results_all = []

    progress_bar = tqdm(
        zip(questions, gt_answers),
        total=len(questions),
        desc=f"Processing {os.path.basename(name)}",
    )

    for q, gt in progress_bar:
        if not q or not gt:
            results_all.append(
                {
                    "question": q,
                    "answer": gt,
                    "pred": "",
                    "raw_output": "",
                    "score": -1,
                }
            )
            continue

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        responses = model.generate([prompt], sampling_params, use_tqdm=False)
        text = responses[0].outputs[0].text.strip()
        pred_letter = extract_boxed_letter(text)

        score = 1.0 if pred_letter and pred_letter.strip() == gt.strip() else 0.0

        results_all.append(
            {
                "question": q,
                "answer": gt,
                "pred": pred_letter,
                "raw_output": text,
                "score": score,
            }
        )

    out_path = name.replace(".json", "_results.json")
    with open(out_path, "w") as f:
        json.dump(results_all, f, indent=4)

    return jsonify({"message": f"Processed {name}, results saved to {out_path}."})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(args.port), threaded=True)

