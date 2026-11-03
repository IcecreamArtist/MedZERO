#!/usr/bin/env python3
"""Remap cached open-ended MCQ answers with a fixed answer-to-option judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

CUR_FILE = Path(__file__).resolve()
REASONER_ROOT = CUR_FILE.parents[2]
if str(REASONER_ROOT) not in sys.path:
    sys.path.insert(0, str(REASONER_ROOT))

from examples.test.eval_mcq_suite import TASKS
from examples.test.eval_mcq_with_tools import (
    JUDGE_SYSTEM_PROMPT,
    _build_judge_prompt,
    _parse_judge_letter,
    resolve_model_dir,
)
from eval_service.config import ModelConfig, ToolConfig
from eval_service.model_service import ModelService


def _load_jsonl(path: Path) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    summary: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if "__summary__" in obj:
                summary = dict(obj["__summary__"])
            elif isinstance(obj, dict):
                rows.append(obj)
            else:
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
    if not rows:
        raise ValueError(f"No evaluation rows found in {path}")
    return summary, rows


def _recover_options(row: Dict[str, Any]) -> Dict[str, str]:
    options = row.get("options")
    if isinstance(options, dict) and options:
        return {str(k): str(v) for k, v in options.items()}
    task = row.get("task")
    example = row.get("original_example")
    if task in TASKS and isinstance(example, dict):
        _, _, recovered = TASKS[task]["adapter"](example)
        return recovered
    raise ValueError("Row lacks options and they cannot be recovered from original_example")


def _recover_judge_prompt(row: Dict[str, Any], options: Dict[str, str]) -> str:
    prompt = row.get("judge_prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    question = str(row.get("question") or "")
    context = str(row.get("context") or "")
    candidate = str(row.get("raw_output") or "")
    if not question or not candidate:
        raise ValueError("Row lacks judge_prompt and cannot reconstruct it")
    return _build_judge_prompt(
        question=question,
        context=context,
        options_dict=options,
        candidate_answer=candidate,
        no_kg_tool=bool(row.get("no_kg_tool", False)),
    )


async def _judge_batch(
    service: ModelService,
    model: str,
    prompts: List[str],
    max_tokens: int,
    *,
    use_chat: bool,
) -> List[str]:
    async def _one(prompt: str) -> str:
        if use_chat:
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "stop": ["\n"],
                "skip_tool_loop": True,
            }
            response = await service.chat_completions_async(body)
            return response["choices"][0]["message"]["content"]
        body = {
            "model": model,
            "prompt": f"{JUDGE_SYSTEM_PROMPT}\n\n{prompt}",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stop": ["\n"],
            "skip_tool_loop": True,
        }
        response = await service.completions_async(body)
        return response["choices"][0]["text"]

    return await asyncio.gather(*[_one(prompt) for prompt in prompts])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--judge_model", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--judge_max_new_tokens", type=int, default=64)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument(
        "--judge_gpu_memory_utilization",
        type=float,
        default=0.2,
        help="Fixed mapper vLLM utilization (kept separate from answerer settings).",
    )
    parser.add_argument(
        "--use_chat",
        action="store_true",
        help="Use chat Completions for Instruct judges (Base judges should keep completion).",
    )
    parser.add_argument(
        "--enforce_eager",
        action="store_true",
        help="Pass --enforce-eager to vLLM.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    summary, rows = _load_jsonl(input_path)
    judge_model = resolve_model_dir(args.judge_model)

    model_cfg = ModelConfig(
        model=judge_model,
        gpu_memory_utilization=args.judge_gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
        num_models=1,
        max_model_len=args.max_model_len,
        enforce_eager=bool(args.enforce_eager),
    )
    tool_cfg = ToolConfig(
        tool_server_url="http://127.0.0.1:1/get_observation",
        max_turns=0,
        min_turns=0,
        truncate_obs_side="left",
        action_stop_tokens="",
        max_obs_length=256,
        enable_mtrl=False,
        mtrl_sep=None,
    )
    tool_cfg.post_init()
    service = ModelService(model_cfg, tool_cfg)
    service.load_model()

    try:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            options_batch = [_recover_options(row) for row in batch]
            prompts = [
                _recover_judge_prompt(row, options)
                for row, options in zip(batch, options_batch)
            ]
            outputs = asyncio.run(
                _judge_batch(
                    service,
                    judge_model,
                    prompts,
                    args.judge_max_new_tokens,
                    use_chat=bool(args.use_chat),
                )
            )
            for row, options, prompt, output in zip(
                batch, options_batch, prompts, outputs
            ):
                pred = _parse_judge_letter(output, options)
                gold = row.get("gold")
                row.update(
                    {
                        "options": options,
                        "judge_prompt": prompt,
                        "judge_raw_output": output,
                        "judge_model": args.judge_model,
                        "pred": pred,
                        "correct": (
                            bool(pred == gold)
                            if isinstance(gold, str) and gold in list("ABCDEFGHIJ")
                            else None
                        ),
                    }
                )
    finally:
        asyncio.run(service.close())

    countable = [row for row in rows if row.get("correct") is not None]
    num_correct = sum(1 for row in countable if row["correct"])
    invalid = sum(1 for row in rows if row.get("pred") is None)
    summary.update(
        {
            "judge_model": args.judge_model,
            "num_counted": len(countable),
            "num_correct": num_correct,
            "accuracy": num_correct / len(countable) if countable else None,
            "judge_invalid_count": invalid,
            "judge_invalid_rate": invalid / len(rows),
            "remapped_from": str(input_path),
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"__summary__": summary}, ensure_ascii=False) + "\n")
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
