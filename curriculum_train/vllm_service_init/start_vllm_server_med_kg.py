#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Medical (KG + Web search) vLLM server for curriculum training.

基于 `start_vllm_server_med_eval.py` 的接口形式（/hello?name=...json），
但改为“多轮对话 + 工具调用”：
- <kg_search>query</kg_search> 触发本地知识图谱检索（kg_search）
- <search>query</search>       触发 Tavily web search（tavily_search）

模型最终必须以 `<answer>X</answer>` 形式输出单个选项字母（A-J）。

依赖：
  - vllm, flask, transformers
  - executor_train/verl_tool/servers/tools 下的 kg_search / tavily_search（通过 sys.path 注入）

环境变量：
  - KG_CSV_PATH: KG CSV 文件路径（默认 <repo>/storage/kg/kg.csv）
  - TAVILY_API_KEY: Tavily API key（若缺失则网页检索不可用）
"""

import argparse
import json
import os
import re
import sys
from typing import Optional, Tuple

from flask import Flask, jsonify, request
from tqdm import tqdm
from transformers import AutoTokenizer
import vllm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MED_NUM_OPTIONS = int(os.getenv("MED_NUM_OPTIONS", "10"))
if not 2 <= MED_NUM_OPTIONS <= 10:
    raise ValueError("MED_NUM_OPTIONS must be between 2 and 10")
MED_VALID_LETTERS = "".join(chr(ord("A") + i) for i in range(MED_NUM_OPTIONS))


###############################################################################
# Prompt
###############################################################################

# 参考：executor_train/verl_tool/utils/dataset/rl_search_dataset.py (L11-L25)
SEARCH_SYSTEM_PROMPT = (
    "You are a medical assistant with access to two external tools that can help your reasoning:\n"
    "1. <search>query</search>: call the web search tool (tavily_search / Tavily API) to retrieve up‑to‑date web or literature information.\n"
    "2. <kg_search>query</kg_search>: call the local medical knowledge graph tool (kg_search) to retrieve structured medical facts "
    "such as diseases, drugs, and adverse events.\n"
    "For non‑trivial questions, you should first use these tools to gather evidence, and then reason and summarize your final answer.\n"
    f"Your final answer for each question MUST be one choice letter from {MED_VALID_LETTERS} wrapped inside <answer> tags, "
    "for example: <answer>C</answer>.\n"
    "Example usage:\n"
    "- When you need web evidence: first output <search>adverse effects of glucocorticoids</search>, wait for the tool result, "
    "then decide the best option and output it as <answer>C</answer>.\n"
    "- When you need structured KG facts: first output <kg_search>common adverse reactions of amoxicillin</kg_search>, "
    "then reason based on the returned triplets and output the final option as <answer>B</answer>.\n"
    "You may call the tools multiple times, but you must always end with exactly one choice letter inside <answer>...</answer>."
)


###############################################################################
# Tool adapters (import from executor_train)
###############################################################################

def _inject_executor_train_to_syspath() -> None:
    """
    让脚本可以直接 import `verl_tool.servers.tools.*`。
    """
    executor_train_dir = os.path.join(REPO_ROOT, "executor_train")
    if executor_train_dir not in sys.path:
        sys.path.insert(0, executor_train_dir)


_inject_executor_train_to_syspath()

# 分开导入：tavily_search 顶层依赖 `pip install tavily`，缺失时不应拖垮 kg_search
KGSearchEngine = None  # type: ignore
TavilySearchEngine = None  # type: ignore
try:
    from verl_tool.servers.tools.kg_search import KGSearchEngine as _KG  # type: ignore

    KGSearchEngine = _KG
except Exception as e:  # pragma: no cover
    print(f"[med-kg] KGSearchEngine import failed: {e}", flush=True)
try:
    from verl_tool.servers.tools.tavily_search import TavilySearchEngine as _TV  # type: ignore

    TavilySearchEngine = _TV
except Exception as e:  # pragma: no cover
    print(
        f"[med-kg] TavilySearchEngine import failed (optional; pip install tavily if web search needed): {e}",
        flush=True,
    )


class ToolRuntime:
    def __init__(self) -> None:
        self.kg = None
        self.tavily = None

        # KG
        kg_path = os.getenv("KG_CSV_PATH", os.path.join(REPO_ROOT, "storage", "kg", "kg.csv"))
        if KGSearchEngine is not None:
            try:
                self.kg = KGSearchEngine(kg_path=kg_path, max_results=10, max_text_length=512)
                print(f"[med-kg] KGSearchEngine ready. kg_path={kg_path}", flush=True)
                if getattr(self.kg, "_faiss_backend", False):
                    n = getattr(self.kg, "num_stored_items", None)
                    print(
                        f"[med-kg] FAISS backend active, num_stored_items={n}",
                        flush=True,
                    )
            except Exception as e:
                print(f"[med-kg] KGSearchEngine init failed: {e}", flush=True)
                self.kg = None

        # Tavily (web search)
        api_key = os.getenv("TAVILY_API_KEY")
        if TavilySearchEngine is not None and api_key:
            try:
                self.tavily = TavilySearchEngine(
                    api_key=api_key,
                    max_results=int(os.getenv("TAVILY_MAX_RESULTS", "5")),
                    search_depth=os.getenv("TAVILY_SEARCH_DEPTH", "advanced"),
                )
                print("[med-kg] TavilySearchEngine ready.", flush=True)
            except Exception as e:
                print(f"[med-kg] TavilySearchEngine init failed: {e}", flush=True)
                self.tavily = None
        else:
            if not api_key:
                print("[med-kg] TAVILY_API_KEY not set; web search will be disabled.", flush=True)

    def kg_search(self, query: str) -> str:
        if self.kg is None:
            return "<kg_result>KG tool not available.</kg_result>"
        results = self.kg.search(query)
        text = self.kg.format_results(query, results)
        return f"<kg_result>{text}</kg_result>"

    def web_search(self, query: str, timeout: int = 60) -> str:
        if self.tavily is None:
            return "<result>Web search tool not available (missing TAVILY_API_KEY?).</result>"
        import asyncio

        async def _run() -> str:
            data = await asyncio.wait_for(self.tavily.search(query), timeout=timeout)
            return TavilySearchEngine.format_result(query, data)  # type: ignore[union-attr]

        formatted: str = ""
        try:
            try:
                formatted = asyncio.run(_run())
            except RuntimeError:
                loop = asyncio.new_event_loop()
                try:
                    asyncio.set_event_loop(loop)
                    formatted = loop.run_until_complete(_run())
                finally:
                    loop.close()
        except asyncio.TimeoutError:
            return f"<result>Search failed: timeout after {timeout}s</result>"
        except Exception as e:
            return f"<result>Search failed: {e}</result>"

        if formatted.startswith("Search for '") and "returned no results" in formatted:
            body = formatted
        else:
            body = f"Search results for '{query}':\n\n{formatted}"
        return f"<result>{body}</result>"


###############################################################################
# Parsing helpers
###############################################################################

ANSWER_RE = re.compile(
    rf"<answer>\s*([{MED_VALID_LETTERS}])\s*</answer>", re.IGNORECASE
)
KG_RE = re.compile(r"<kg_search>(.*?)</kg_search>", re.DOTALL | re.IGNORECASE)
SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)


def extract_answer_letter(text: str) -> str:
    matches = ANSWER_RE.findall(text or "")
    if not matches:
        return ""
    return matches[-1].upper().strip()


def extract_tool_call(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    返回 (tool_name, query)，tool_name in {"kg_search", "search"}。
    优先：先找 kg_search，再找 search（可按需调整）。
    """
    if not text:
        return None, None
    m = KG_RE.search(text)
    if m:
        q = (m.group(1) or "").strip()
        return "kg_search", q
    m = SEARCH_RE.search(text)
    if m:
        q = (m.group(1) or "").strip()
        return "search", q
    return None, None


###############################################################################
# Core generation loop
###############################################################################

def generate_with_search_tools(
    question: str,
    tokenizer: AutoTokenizer,
    model: vllm.LLM,
    sampling_params: vllm.SamplingParams,
    tools: ToolRuntime,
    max_turns: int = 6,
) -> Tuple[str, str]:
    """
    返回 (final_answer_letter, raw_trace_text)
    raw_trace_text 用于 debug / 记录。
    """
    messages = [
        {"role": "system", "content": SEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    trace_parts = []

    for _turn in range(max_turns):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        responses = model.generate([prompt], sampling_params, use_tqdm=False)
        assistant_text = responses[0].outputs[0].text.strip()
        trace_parts.append(f"[assistant]\n{assistant_text}")
        messages.append({"role": "assistant", "content": assistant_text})

        ans = extract_answer_letter(assistant_text)
        if ans:
            return ans, "\n\n".join(trace_parts)

        tool_name, query = extract_tool_call(assistant_text)
        if tool_name and query:
            if tool_name == "kg_search":
                obs = tools.kg_search(query)
                trace_parts.append(f"[kg_search query]\n{query}\n\n[kg_search obs]\n{obs}")
                messages.append({"role": "user", "content": obs})
                continue
            if tool_name == "search":
                obs = tools.web_search(query)
                trace_parts.append(f"[search query]\n{query}\n\n[search obs]\n{obs}")
                messages.append({"role": "user", "content": obs})
                continue

        # 没有工具调用也没有答案：继续下一轮，让模型自行收敛
        messages.append(
            {
                "role": "user",
                "content": "Please either call <search>...</search> or <kg_search>...</kg_search> if needed, "
                "or provide the final answer as <answer>X</answer>.",
            }
        )

    # 兜底：最后一轮仍未给出 <answer>，返回空
    return "", "\n\n".join(trace_parts)


###############################################################################
# Flask server (same contract as med_eval)
###############################################################################

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=str, default="5102")
parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-4B-Base")
parser.add_argument(
    "--gpu_mem_util",
    type=float,
    default=0.2,
    help="The maximum GPU memory utilization fraction for vLLM.",
)
parser.add_argument(
    "--max_model_len",
    type=int,
    default=6144,
    help="Maximum model context length for vLLM KV cache sizing.",
)
parser.add_argument("--max_turns", type=int, default=6)
parser.add_argument(
    "--max_tokens",
    type=int,
    default=128,
    help="Maximum generated tokens per reward server turn.",
)
args = parser.parse_args()

print("[med-kg] Loading model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(args.model_path)
# 小显存或低 gpu_memory_utilization 时 torch.compile 后 KV 可能为负；设 MED_KG_VLLM_ENFORCE_EAGER=1 可关掉 compile
_enforce_eager = os.getenv("MED_KG_VLLM_ENFORCE_EAGER", "").lower() in ("1", "true", "yes")
model = vllm.LLM(
    model=args.model_path,
    tokenizer=args.model_path,
    gpu_memory_utilization=args.gpu_mem_util,
    max_model_len=args.max_model_len,
    enforce_eager=_enforce_eager,
)

sampling_params = vllm.SamplingParams(
    max_tokens=args.max_tokens,
    temperature=0.2,
    top_p=0.9,
    n=1,
    stop_token_ids=[tokenizer.eos_token_id],
)

tools = ToolRuntime()
app = Flask(__name__)


@app.route("/hello", methods=["GET"])
def hello():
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

        try:
            pred_letter, raw_trace = generate_with_search_tools(
                q,
                tokenizer=tokenizer,
                model=model,
                sampling_params=sampling_params,
                tools=tools,
                max_turns=args.max_turns,
            )
        except Exception as e:
            results_all.append(
                {
                    "question": q,
                    "answer": gt,
                    "pred": "",
                    "raw_output": f"[exception] {e}",
                    "score": -1,
                }
            )
            continue

        score = 1.0 if pred_letter and pred_letter.strip() == gt.strip() else 0.0
        results_all.append(
            {
                "question": q,
                "answer": gt,
                "pred": pred_letter,
                "raw_output": raw_trace,
                "score": score,
            }
        )

    out_path = name.replace(".json", "_results.json")
    with open(out_path, "w") as f:
        json.dump(results_all, f, indent=4, ensure_ascii=False)

    return jsonify({"message": f"Processed {name}, results saved to {out_path}."})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(args.port), threaded=True)
