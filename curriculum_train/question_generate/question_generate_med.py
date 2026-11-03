import os
import json
from typing import List

import regex as re
import torch
import vllm
from transformers import AutoTokenizer
from vllm.outputs import RequestOutput


STORAGE_PATH = os.getenv("STORAGE_PATH")


def extract_boxed(text: str) -> List[str]:
    """Extract all contents inside \\boxed{...} (non‑greedy, supports nested braces)."""
    results, i = [], 0
    prefix = r"\boxed{"
    plen = len(prefix)

    while True:
        start = text.find(prefix, i)
        if start == -1:
            break

        j = start + plen
        depth = 1
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1

        results.append(text[start + plen : j - 1])
        i = j

    return results


def extract_triplets(text: str) -> List[dict]:
    blocks = re.findall(r"<triplets>(.*?)</triplets>", text, re.DOTALL | re.IGNORECASE)
    if not blocks:
        return []
    triplets = []
    seen = set()
    for raw_line in blocks[-1].splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) != 3 or [part.lower() for part in parts] == [
            "head",
            "relation",
            "tail",
        ]:
            continue
        if not all(parts):
            continue
        key = tuple(parts)
        if key in seen:
            continue
        seen.add(key)
        triplets.append({"head": parts[0], "relation": parts[1], "tail": parts[2]})
    return triplets


def main(args):
    if not 2 <= args.num_options <= 10:
        raise ValueError("--num_options must be between 2 and 10")
    option_letters = [chr(ord("A") + i) for i in range(args.num_options)]
    last_letter = option_letters[-1]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        seed=int(args.seed) + int(args.suffix or 0),
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    # Medical multiple‑choice question generation prompt
    chat = [
        {
            "role": "system",
            "content": (
                "You are an expert clinical educator and board-exam question writer in internal medicine and critical care.\n"
                "You will write new, high-quality, expert-level multiple-choice questions similar to major board exams.\n"
                "\n"
                "Each question MUST:\n"
                "1. Describe a realistic patient with age, sex, key comorbidities, current presentation, vital signs, relevant physical exam, and key labs/imaging.\n"
                "2. Focus on a non-trivial diagnostic or management decision where several options are plausible.\n"
                f"3. Provide exactly {args.num_options} answer choices labeled (A) through ({last_letter}), each concise and mutually exclusive.\n"
                "4. Have a single best answer.\n"
                "5. Propose 3-8 concise medical knowledge triplets supporting the vignette.\n"
                "\n"
                "Output format (STRICT):\n"
                "<question>\n"
                f"{{Full clinical vignette text followed by the {args.num_options} answer choices (A)–({last_letter})}}\n"
                "</question>\n"
                "<triplets>\n"
                "head,relation,tail\n"
                "... one triplet per line, using short English phrases ...\n"
                "</triplets>\n"
                "\\boxed{X}\n"
                f"where X is the single best option letter from A to {last_letter}.\n"
                "Do NOT output explanations or any extra markup."
            ),
        },
        {
            "role": "user",
            "content": (
                "Generate one new, expert-level clinical multiple-choice question now, "
                "following the required format."
            ),
        },
    ]

    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=True,
        )
    else:
        prompt = "system: " + chat[0]["content"] + "\n" + "user: " + chat[1]["content"]

    sample_params = vllm.SamplingParams(
        max_tokens=4096,
        temperature=1.0,
        top_p=0.95,
        n=1,
        stop_token_ids=[tokenizer.eos_token_id],
    )

    completions: List[RequestOutput] = model.generate(
        [prompt] * args.num_samples, sampling_params=sample_params
    )
    results = []
    for completion in completions:
        response = completion.outputs[0].text
        try:
            questions = re.findall(r"<question>(.*?)</question>", response, re.DOTALL)
            answers = extract_boxed(response)
            triplets = extract_triplets(response)

            if questions and answers:
                question = questions[-1].strip()
                answer = answers[-1].strip().upper()
                labels = re.findall(r"(?m)^\s*\(([A-J])\)", question)
                valid_format = labels == option_letters and answer in option_letters
                results.append(
                    {
                        "question": question,
                        "answer": answer if valid_format else "",
                        "score": 0 if valid_format else -1,
                        "num_options": args.num_options,
                        "valid_option_format": valid_format,
                        "triplets": triplets,
                        "valid_triplet_count": len(triplets),
                    }
                )
            else:
                results.append({"question": response, "answer": "", "score": -1})
        except Exception:
            results.append({"question": response, "answer": "", "score": -1})

    os.makedirs(f"{STORAGE_PATH}/generated_question", exist_ok=True)
    with open(
        f"{STORAGE_PATH}/generated_question/{args.save_name}_{args.suffix}.json", "w"
    ) as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base")
    parser.add_argument(
        "--num_samples", type=int, default=1250, help="Number of samples to generate"
    )
    parser.add_argument("--suffix", type=str, default="", help="Suffix for worker id")
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("MEDZERO_SEED", "1")),
        help="Base generation seed; worker suffix is added to it.",
    )
    parser.add_argument(
        "--num_options",
        type=int,
        default=int(os.environ.get("MED_NUM_OPTIONS", "10")),
        help="Number of generated answer options (E4 uses 4, 6, or 10).",
    )
    parser.add_argument("--save_name", type=str, default="", help="Experiment name")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="GPU memory utilization")
    args = parser.parse_args()

    main(args)

