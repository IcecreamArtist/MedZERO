import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset

# ---------------------------------------------------------------------------
# 让脚本无论从哪个工作目录运行，都能找到 reasoner_train/examples/test 下的模块
# ---------------------------------------------------------------------------
CUR_FILE = Path(__file__).resolve()
REASONER_ROOT = CUR_FILE.parents[2]  # .../reasoner_train
AGENT0_ROOT = REASONER_ROOT.parent
if str(REASONER_ROOT) not in sys.path:
    sys.path.insert(0, str(REASONER_ROOT))

# 复用现有的 MCQ 适配和答案解析逻辑
from examples.test.eval_mcq_suite import (  # type: ignore
    HF_MODEL_ID_RE,
    TASKS,
    apply_dataset_filter,
    extract_choice_letter_anchored,
)

from eval_service.config import ModelConfig, ToolConfig
from eval_service.model_service import ModelService

TOOL_KG_TAG_RE = re.compile(r"<kg_search>.*?</kg_search>", re.IGNORECASE | re.DOTALL)
TOOL_SEARCH_TAG_RE = re.compile(r"<search>.*?</search>", re.IGNORECASE | re.DOTALL)
TOOL_TAVILY_TAG_RE = re.compile(r"<tavily_search>.*?</tavily_search>", re.IGNORECASE | re.DOTALL)

_DEFAULT_TAVILY_KEY_FILE = Path(os.environ["TAVILY_API_KEY_FILE"]) if os.environ.get("TAVILY_API_KEY_FILE") else None

# System prompt：单工具 kg_search + open-ended（非 <answer> 选项字母）
OPEN_ENDED_KG_SYSTEM_PROMPT = (
    "You are a medical assistant with access to one external tool that can help your reasoning:\n"
    "Tool syntax: put short English keywords between the tags, e.g. <kg_search>amoxicillin common adverse effects</kg_search>. "
    "That calls the local medical knowledge graph (kg_search) for structured facts (diseases, drugs, adverse events, etc.).\n"
    "For non-trivial questions, use the tool to gather evidence, then reason and write your final answer in your own words.\n"
    "\n"
    "Important:\n"
    "- You may call the tool multiple times.\n"
    "- Do not copy the placeholder word 'query' or angle-bracket examples literally; write real search keywords inside <kg_search>...</kg_search>.\n"
    "- Your final answer MUST be a free-form explanation in natural language (NOT only a single option letter).\n"
    "- Do NOT end the whole reply with just A/B/C/D as the only content.\n"
    "- End with a line starting with exactly 'Conclusion:' summarizing your clinical decision in plain language.\n"
)

# Tavily + KG：与 rl_search_dataset / reasoner 训练工具描述一致，但评测为 open-ended + judge
OPEN_ENDED_TAVILY_KG_SYSTEM_PROMPT = (
    "You are a medical assistant with access to two external tools that can help your reasoning:\n"
    "1. <search>query</search> (or <tavily_search>query</tavily_search>): call the Tavily web search tool to retrieve up‑to‑date web or literature information.\n"
    "2. <kg_search>query</kg_search>: call the local medical knowledge graph tool (kg_search) to retrieve structured medical facts "
    "such as diseases, drugs, and adverse events.\n"
    "For non‑trivial questions, you should first use these tools to gather evidence, then reason in your own words.\n"
    "\n"
    "Important (open-ended evaluation):\n"
    "- You may call the tools multiple times.\n"
    "- Do not copy placeholder examples literally; write real keywords inside the tags.\n"
    "- Your final answer MUST be a free-form explanation in natural language (NOT only a single option letter).\n"
    "- Do NOT end the whole reply with just A/B/C/D as the only content.\n"
    "- End with a line starting with exactly 'Conclusion:' summarizing your clinical decision in plain language.\n"
)

OPEN_ENDED_TAVILY_ONLY_SYSTEM_PROMPT = (
    "You are a medical assistant with access to one external tool: Tavily web search.\n"
    "Use <search>query</search> or <tavily_search>query</tavily_search> with short concrete English queries.\n"
    "Gather evidence, then write a free-form explanation and end with a line starting with exactly 'Conclusion:'.\n"
    "Do NOT end with only a single option letter.\n"
)

# 对照实验：无外部工具、无 KG，仅靠模型内化知识长答（judge 流程与 KG 组相同）
OPEN_ENDED_NO_KG_SYSTEM_PROMPT = (
    "You are a medical assistant. Answer using only your parametric knowledge.\n"
    "You do NOT have access to tools, web search, or an external knowledge graph.\n"
    "Write a structured explanation, then end with a line starting with exactly 'Conclusion:' "
    "that states your clinical decision in plain language.\n"
    "Do NOT fabricate citations or pretend to have retrieved evidence.\n"
    "Your reply must be explanatory text, not only a single option letter (A/B/C/...).\n"
)


def build_open_ended_no_tool_user_prompt(base_prompt: str) -> str:
    """无工具对照：user 侧不提及 kg_search / 工具调用。"""
    return (
        "You are solving a medical question without any tools (closed-book).\n"
        "Reason from the question (and any context given in the prompt) using your own medical knowledge.\n"
        "Write a long-form answer in natural language, then finish with a line starting with exactly 'Conclusion:'.\n"
        "Do NOT output a single choice letter (A/B/C/...) as your only answer.\n\n"
        f"{base_prompt.strip()}\n"
    )


JUDGE_SYSTEM_PROMPT = (
    "You map a free-form medical answer to exactly one multiple-choice letter.\n"
    "Rules: no tools; no explanation; no punctuation; no words.\n"
    "Output exactly one character: the capital letter of the best-matching option (A–J).\n"
    "If unsure, pick the closest option letter anyway."
)

JUDGE_ECHO_MARKERS = (
    "strict evaluator",
    "multiple-choice medical",
    "choose the single option",
    "output only the single letter",
    "no tools",
)


def _contains_tool(tool_types_csv: str, name: str) -> bool:
    parts = [p.strip() for p in (tool_types_csv or "").split(",") if p.strip()]
    return name in parts


def wait_tool_server_listen_ready(
    tool_server_url: str,
    max_wait_sec: int = 180,
    poll_sec: float = 0.25,
) -> None:
    """
    verl_tool 多进程：backend 先就绪，主路由最后才 bind 对外端口。
    避免 sleep(5) 后立即连 /health 时出现 Connection refused。
    """
    import requests

    health_url = tool_server_url.replace("/get_observation", "/health")
    deadline = time.time() + max_wait_sec
    last_err: Optional[BaseException] = None
    while time.time() < deadline:
        try:
            resp = requests.get(health_url, timeout=5)
            if resp.status_code == 200:
                return
            last_err = RuntimeError(f"HTTP {resp.status_code}")
        except Exception as e:
            last_err = e
        time.sleep(poll_sec)
    raise RuntimeError(
        f"Tool server did not become reachable at {health_url} within {max_wait_sec}s (last error: {last_err})"
    )


def build_open_ended_tool_user_prompt(
    base_prompt: str,
    force_tool_use: bool,
    tool_types: str,
) -> str:
    """User 侧强调先工具后作答；支持 tavily_search 与 kg_search（与 reasoner 训练一致）。"""
    req = "You should use tools to gather evidence before deciding.\n"
    if _contains_tool(tool_types, "tavily_search"):
        req += (
            "If web evidence is needed, emit <search>...</search> or <tavily_search>...</tavily_search> "
            "with real English keywords (about 3–12 words).\n"
        )
    if _contains_tool(tool_types, "kg_search"):
        req += (
            "If structured medical facts are needed, emit <kg_search>your keywords here</kg_search> with real terms (about 3–12 words).\n"
            "Do not output the literal substring 'query' as the only content inside the tags.\n"
        )
    if force_tool_use:
        req += "You MUST call at least one tool before the final answer.\n"

    return (
        "You are solving a medical question with tool support (open-ended).\n"
        f"{req}"
        "After collecting enough evidence, write a long-form answer in natural language. "
        "End with a line starting with exactly 'Conclusion:' summarizing your final decision.\n"
        "Do NOT output a single choice letter (A/B/C/...) as your only answer.\n\n"
        f"{base_prompt.strip()}\n"
    )


def _preflight_health(tool_server_url: str) -> None:
    import requests

    health_url = tool_server_url.replace("/get_observation", "/health")
    last_err: Optional[Exception] = None
    for _ in range(120):
        try:
            resp = requests.get(health_url, timeout=5)
            resp.raise_for_status()
            last_err = None
            break
        except Exception as e:
            last_err = e
            time.sleep(1)
    if last_err is not None:
        raise RuntimeError(f"tool server health check failed after retries: {last_err}")


def preflight_tool_server_for_eval(tool_server_url: str, tool_types: str) -> None:
    """按 tool_types 探测 kg_search / tavily_search；Tavily 失败仅告警（与 Agent0 一致）。"""
    import requests

    _preflight_health(tool_server_url)

    def _probe(action: str, timeout_sec: int = 60) -> dict:
        payload = {
            "trajectory_ids": [f"preflight-{int(time.time() * 1000)}"],
            "actions": [action],
            "finish": [False],
        }
        r = requests.post(tool_server_url, json=payload, timeout=timeout_sec)
        r.raise_for_status()
        return r.json()

    if _contains_tool(tool_types, "tavily_search"):
        tav_last_err: Optional[BaseException] = None
        tav_ok = False
        for _ in range(3):
            try:
                out = _probe("<tavily_search>what is aspirin</tavily_search>", timeout_sec=90)
                obs = (out.get("observations") or [""])[0]
                valid = bool((out.get("valids") or [False])[0])
                obs_s = str(obs)
                if valid and ("Search results for" in obs_s or "Page 1:" in obs_s):
                    tav_ok = True
                    break
                tav_last_err = RuntimeError(
                    f"tavily preflight invalid: valid={valid}, obs={str(obs)[:200]}"
                )
            except Exception as e:
                tav_last_err = e
                time.sleep(1)
        if not tav_ok:
            print(f"[tools-eval] ⚠ tavily_search preflight soft-failed: {tav_last_err}")

    if _contains_tool(tool_types, "kg_search"):
        out = _probe("<kg_search>aspirin adverse reaction</kg_search>", timeout_sec=30)
        obs = (out.get("observations") or [""])[0]
        valid = bool((out.get("valids") or [False])[0])
        if (not valid) or ("No valid KG search query found" in str(obs)):
            raise RuntimeError(
                "kg_search preflight failed: tool server did not execute KG search. "
                f"valid={valid}, observation={str(obs)[:200]}"
            )


def _default_kg_csv_path() -> Optional[Path]:
    candidates = [
        REASONER_ROOT.parent / "storage" / "kg" / "kg.csv",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _extract_question_context_from_mcq_prompt(mcq_prompt: str) -> Tuple[str, str]:
    """
    The existing adapters build a MCQ prompt with markers:
      - optional: "Context:\\n...\\n\\n"
      - "Question: ...\\nOptions:"
    We parse out Context and Question so that we can re-prompt without providing Options.
    """
    if not mcq_prompt:
        return "", ""

    ctx = ""
    ctx_m = re.search(r"Context:\n(.*?)\n\nQuestion:\s*", mcq_prompt, flags=re.DOTALL)
    if ctx_m:
        ctx = ctx_m.group(1).strip()

    q = ""
    q_m = re.search(r"Question:\s*(.*?)\nOptions:\s*", mcq_prompt, flags=re.DOTALL)
    if q_m:
        q = q_m.group(1).strip()
    else:
        q_m2 = re.search(r"Question:\s*(.*)$", mcq_prompt, flags=re.DOTALL)
        if q_m2:
            q = q_m2.group(1).strip()

    return q, ctx


def _render_options(options_dict: Dict[str, str]) -> str:
    order = [k for k in list("ABCDEFGHIJ") if k in options_dict]
    if not order:
        order = sorted(options_dict.keys())
    return "\n".join([f"{k}. {str(options_dict[k]).strip()}" for k in order])


def _build_open_ended_prompt(question: str, context: str) -> str:
    ctx_block = f"Context:\n{context.strip()}\n\n" if context else ""
    return (
        "Answer the following medical question with a long, free-form explanation.\n"
        "End with a single line starting with exactly 'Conclusion:' summarizing your final decision.\n\n"
        f"{ctx_block}"
        f"Question: {question.strip()}\n\n"
        "Long answer:\n"
    )


def _truncate_for_judge(text: str, max_chars: int = 2200) -> str:
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    return t[-max_chars:]


def _prepare_candidate_for_judge(raw_answer: str, max_chars: int = 2200) -> str:
    """
    Strip tool markup (so the judge does not match on XML), prefer the final Conclusion block,
    then tail-truncate to keep the prompt small and option-focused.
    """
    t = (raw_answer or "").strip()
    t = TOOL_KG_TAG_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    low = t.lower()
    key = "conclusion:"
    idx = low.rfind(key)
    if idx != -1:
        t = t[idx:]
    return _truncate_for_judge(t, max_chars=max_chars)


def _parse_judge_letter(raw_output: str, options_dict: Dict[str, str]) -> Optional[str]:
    """
    Parse judge completion into A–J. Avoid taking the last letter from a long prompt-echo blob.
    """
    if not raw_output:
        return None
    text = raw_output.strip()
    low = text.lower()

    m = re.match(r"^([A-J])\s*$", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()

    line0 = text.split("\n", 1)[0].strip()
    m0 = re.match(r"^([A-J])\b", line0, flags=re.IGNORECASE)
    if m0:
        return m0.group(1).upper()

    if len(text) > 120 and any(marker in low for marker in JUDGE_ECHO_MARKERS):
        for line in text.split("\n"):
            s = line.strip()
            if not s:
                continue
            if re.match(r"^([A-J])[\s\.\)\,]*$", s, flags=re.IGNORECASE):
                return s[0].upper()
        return None

    return extract_choice_letter_anchored(text, options_dict)


def _build_judge_prompt(
    question: str,
    context: str,
    options_dict: Dict[str, str],
    candidate_answer: str,
    *,
    no_kg_tool: bool = False,
) -> str:
    ctx_block = f"Context:\n{context.strip()}\n\n" if context else ""
    opt_block = _render_options(options_dict)
    cand = _prepare_candidate_for_judge(candidate_answer)
    cand_label = (
        "Candidate answer (may start at Conclusion):\n"
        if no_kg_tool
        else "Candidate summary (tool markup removed; may start at Conclusion):\n"
    )
    return (
        f"{ctx_block}"
        f"Question: {question.strip()}\n\n"
        f"Options:\n{opt_block}\n\n"
        f"{cand_label}"
        f"{cand}\n\n"
        "Reply with exactly one capital letter (A–J) that best matches the candidate. "
        "Nothing else.\n"
        "Letter: "
    )


def _is_existing_local_dir(p: str) -> bool:
    try:
        return Path(p).expanduser().resolve().is_dir()
    except Exception:
        return False


def resolve_model_dir(model_dir_arg: str) -> str:
    s = (model_dir_arg or "").strip()
    if _is_existing_local_dir(s):
        return str(Path(s).expanduser().resolve())
    if HF_MODEL_ID_RE.match(s):
        return s
    raise FileNotFoundError(
        f"--model_dir '{model_dir_arg}' 既不是已存在的本地目录，也不是 HuggingFace 模型 id（org/name）。"
    )


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


_ALLOWED_EVAL_TOOLS = frozenset({"kg_search", "tavily_search"})


def _normalize_tool_types(s: str) -> str:
    """允许 kg_search、tavily_search 或其组合（与 verl_tool serve 一致，顺序固定为 tavily_search,kg_search）。"""
    parts = [p.strip() for p in (s or "").split(",") if p.strip()]
    if not parts:
        return "tavily_search,kg_search"
    bad = [p for p in parts if p not in _ALLOWED_EVAL_TOOLS]
    if bad:
        if "bing_search" in bad:
            raise ValueError("bing_search 已移除，请改用 tavily_search（与 reasoner 训练一致）。")
        raise ValueError(f"不支持的 tool_types: {bad}。允许: kg_search, tavily_search")
    ordered: List[str] = []
    for name in ("tavily_search", "kg_search"):
        if name in parts and name not in ordered:
            ordered.append(name)
    return ",".join(ordered)


def _open_ended_system_prompt_for_tools(tool_types: str) -> str:
    has_t = _contains_tool(tool_types, "tavily_search")
    has_k = _contains_tool(tool_types, "kg_search")
    if has_t and has_k:
        return OPEN_ENDED_TAVILY_KG_SYSTEM_PROMPT
    if has_t:
        return OPEN_ENDED_TAVILY_ONLY_SYSTEM_PROMPT
    return OPEN_ENDED_KG_SYSTEM_PROMPT


def _action_stop_tokens_for_tools(tool_types: str) -> str:
    toks: List[str] = []
    if _contains_tool(tool_types, "tavily_search"):
        toks.extend(["</search>", "</tavily_search>"])
    if _contains_tool(tool_types, "kg_search"):
        toks.append("</kg_search>")
    return ",".join(toks) if toks else "</kg_search>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="本地模型权重目录（训练好的 reasoner checkpoint 下的 huggingface 目录）",
    )
    ap.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list(TASKS.keys()),
        help="下游评测任务名称（与 eval_mcq_suite.py 一致）",
    )
    ap.add_argument(
        "--split",
        type=str,
        default="test",
        help="数据集 split（默认 test）",
    )
    ap.add_argument(
        "--out_jsonl",
        type=str,
        required=True,
        help="输出 JSONL 路径（包含每条样本与 summary）",
    )
    ap.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="一次发送到带工具模型的 batch size",
    )
    ap.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="单次生成的最大 token 数（默认用 TASKS 里的设定）",
    )
    ap.add_argument(
        "--judge_max_new_tokens",
        type=int,
        default=64,
        help="judge 阶段最大生成 token（默认 64，略宽裕以便 8B 稳定输出单字母）",
    )
    ap.add_argument(
        "--judge_model",
        type=str,
        default="Qwen/Qwen3-4B-Base",
        help=(
            "固定 answer-to-option mapper 模型。默认 Qwen/Qwen3-4B-Base；"
            "传 same 可复用 answerer。若与 answerer 不同，将先关闭 answerer 再顺序加载 judge。"
        ),
    )
    ap.add_argument(
        "--max_samples",
        type=int,
        default=-1,
        help="最大样本数（-1 为全量）",
    )
    ap.add_argument(
        "--tool_workers",
        type=int,
        default=8,
        help="tool server 每个工具的并发 worker 数",
    )
    ap.add_argument(
        "--tool_types",
        type=str,
        default=os.getenv("EVAL_TOOL_TYPES", "tavily_search,kg_search"),
        help="kg_search、tavily_search 或 tavily_search,kg_search（与 reasoner 训练一致）。默认 EVAL_TOOL_TYPES。",
    )
    ap.add_argument(
        "--tavily_api_key",
        type=str,
        default=os.getenv("TAVILY_API_KEY", ""),
        help="启用 tavily_search 时传入；也可依赖环境变量或 --tavily_api_key_file。",
    )
    ap.add_argument(
        "--tavily_api_key_file",
        type=str,
        default="",
        help="Optional path to a file that contains one Tavily API key. Prefer TAVILY_API_KEY.",
    )
    ap.add_argument(
        "--max_turns",
        type=int,
        default=4,
        help="带工具推理的最大轮数（与训练时保持一致即可）",
    )
    ap.add_argument(
        "--min_turns",
        type=int,
        default=0,
        help=(
            "传给 ToolConfig.min_turns。open-ended 评测里 judge 阶段不能强制多轮工具；"
            "请保持为 0。answerer 侧是否强制用 kg 由 --force_tool_use 与重试逻辑解决。"
        ),
    )
    ap.add_argument(
        "--max_obs_length",
        type=int,
        default=1536,
        help="tool observation 最长长度（token 数）",
    )
    ap.add_argument(
        "--max_model_len",
        type=int,
        default=8192,
        help=(
            "vLLM 引擎上下文长度上限（需与显存匹配）。多轮 kg_search 拼接易超过 4096，"
            "默认 8192；仍超长时 ModelService 会从左侧截断 prompt。"
        ),
    )
    ap.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=int(os.getenv("EVAL_TENSOR_PARALLEL_SIZE", "1")),
        help="vLLM tensor parallel；与 CUDA_VISIBLE_DEVICES 中可见 GPU 数量一致或可整除。",
    )
    ap.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=float(os.getenv("EVAL_GPU_MEMORY_UTILIZATION", "0.32")),
        help="vLLM --gpu-memory-utilization",
    )
    ap.add_argument(
        "--judge_gpu_memory_utilization",
        type=float,
        default=float(os.getenv("EVAL_JUDGE_GPU_MEMORY_UTILIZATION", "0.2")),
        help="Independent fixed-judge vLLM utilization; keep low for sequential reload.",
    )
    ap.add_argument(
        "--enforce_eager",
        action="store_true",
        help="Pass --enforce-eager to vLLM (disable CUDA graphs; more stable, slower).",
    )
    ap.add_argument(
        "--force_tool_use",
        action="store_true",
        help="强制在提示中要求至少调用一次工具（默认开启）。",
    )
    ap.add_argument(
        "--no_force_tool_use",
        action="store_true",
        help="关闭“至少调用一次工具”的强制要求。",
    )
    ap.add_argument(
        "--tool_call_retries",
        type=int,
        default=2,
        help="当模型未产生任何工具标签时的重试次数（默认 2）。",
    )
    ap.add_argument(
        "--tool_server_url",
        type=str,
        default=None,
        help="外部已启动的 tool server URL（如 http://127.0.0.1:30150/get_observation）。"
        "如果提供，将使用外部 server 而不自己启动新的。"
        "如果不提供，将自动启动一个新的 tool server。",
    )
    ap.add_argument(
        "--strict_preflight",
        action="store_true",
        help="若开启，preflight 失败会直接退出；默认仅告警并继续。",
    )
    ap.add_argument(
        "--no_kg_tool",
        action="store_true",
        help="对照实验：不启动 tool server、不使用 kg_search；模型直接长答后与同一 judge 对齐选项。",
    )
    args = ap.parse_args()

    if args.no_kg_tool:
        tool_types = "none"
        force_tool_use = False
        print("[tools-eval] Mode: baseline (no_kg_tool) — direct answer, no tool server")
    else:
        tool_types = _normalize_tool_types(args.tool_types)
        print(f"[tools-eval] tool_types={tool_types}")
        force_tool_use = True
        if args.no_force_tool_use:
            force_tool_use = False
        elif args.force_tool_use:
            force_tool_use = True

    def _resolve_tavily_key() -> str:
        k = (args.tavily_api_key or "").strip()
        if k:
            return k
        raw_tf = (args.tavily_api_key_file or "").strip()
        tf = Path(raw_tf) if raw_tf else _DEFAULT_TAVILY_KEY_FILE
        if tf is not None and tf.is_file():
            for line in tf.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
        return ""

    # -------------------- 准备任务与数据 -------------------- #
    spec = TASKS[args.task]
    ds_path = spec["hf_path"]
    ds_name = spec["hf_name"]

    print(f"[tools-eval] Loading dataset: {ds_path} ({ds_name}), split: {args.split}")
    ds = load_dataset(ds_path, ds_name, split=args.split)
    print(f"[tools-eval] Total samples (before filter): {len(ds)}")

    ds = apply_dataset_filter(ds, spec.get("hf_filter", None))
    print(f"[tools-eval] Total samples (after filter):  {len(ds)}")

    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
        print(f"[tools-eval] Limited to {len(ds)} samples")

    examples = [ds[i] for i in range(len(ds))]

    # -------------------- 启动或使用外部 tool server -------------------- #
    tool_proc = None
    if args.no_kg_tool:
        if args.tool_server_url:
            print("[tools-eval] ⚠ --no_kg_tool: ignoring --tool_server_url")
        tool_server_url = "http://127.0.0.1:1/get_observation"
        print("[tools-eval] No tool server (--no_kg_tool); dummy tool_server_url for ModelConfig only")
    elif args.tool_server_url:
        tool_server_url = args.tool_server_url
        print(f"[tools-eval] Using external tool server: {tool_server_url}")
        try:
            import requests

            health_url = tool_server_url.replace("/get_observation", "/health")
            resp = requests.get(health_url, timeout=2)
            if resp.status_code == 200:
                print(f"[tools-eval] ✓ External tool server is healthy")
            else:
                print(f"[tools-eval] ⚠ External tool server health check returned {resp.status_code}")
        except Exception as e:
            print(f"[tools-eval] ⚠ Could not verify external tool server health: {e}")
            print(f"[tools-eval] Continuing anyway...")
    else:
        host = "127.0.0.1"
        port = find_free_port()
        tool_server_url = f"http://{host}:{port}/get_observation"

        env = os.environ.copy()
        existing_py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{REASONER_ROOT}:{existing_py_path}" if existing_py_path else str(REASONER_ROOT)
        )
        kg_csv = (env.get("KG_CSV_PATH") or "").strip()
        if not kg_csv:
            default_kg = _default_kg_csv_path()
            if default_kg is not None:
                env["KG_CSV_PATH"] = str(default_kg)
                print(f"[tools-eval] KG_CSV_PATH not set; using default: {default_kg}")
            else:
                print(
                    "[tools-eval] ⚠ KG_CSV_PATH is not set and no default kg.csv found under expected paths."
                )

        if _contains_tool(tool_types, "tavily_search"):
            tk = _resolve_tavily_key()
            if not tk:
                raise ValueError(
                    "tool_types 包含 tavily_search 但未找到 Tavily API key。"
                    "Set TAVILY_API_KEY or pass --tavily_api_key."
                )
            env["TAVILY_API_KEY"] = tk

        cmd = [
            sys.executable,
            "-m",
            "verl_tool.servers.serve",
            "--host",
            host,
            "--port",
            str(port),
            "--tool_type",
            tool_types,
            "--workers_per_tool",
            str(args.tool_workers),
        ]
        print(f"[tools-eval] Starting new tool server: {' '.join(cmd)}")
        tool_proc = subprocess.Popen(cmd, env=env)
        print(
            f"[tools-eval] Waiting for router /health (multi-worker servers bind the public port last)..."
        )
        wait_tool_server_listen_ready(tool_server_url)
        print(f"[tools-eval] Tool server ready at {tool_server_url}")

    if not args.no_kg_tool:
        print(f"[tools-eval] Running tool-server preflight (tool_types={tool_types})...")
        try:
            preflight_tool_server_for_eval(tool_server_url, tool_types)
            print("[tools-eval] ✓ Tool-server preflight passed")
        except Exception as e:
            if args.strict_preflight:
                raise
            print(f"[tools-eval] ⚠ Preflight failed but continuing: {e}")

    # -------------------- 初始化 ModelService（带工具） -------------------- #
    model_dir_resolved = resolve_model_dir(args.model_dir)
    print(f"[tools-eval] Using model_dir: {model_dir_resolved}")
    system_prompt_eval = ""
    if not args.no_kg_tool:
        system_prompt_eval = _open_ended_system_prompt_for_tools(tool_types)

    model_cfg = ModelConfig(
        model=model_dir_resolved,
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        tensor_parallel_size=int(args.tensor_parallel_size),
        trust_remote_code=True,
        num_models=1,
        max_model_len=int(args.max_model_len),
        enforce_eager=bool(args.enforce_eager),
    )
    print(f"[tools-eval] vLLM max_model_len={model_cfg.max_model_len}")
    if int(args.min_turns) != 0:
        print(
            "[tools-eval] ⚠ --min_turns!=0 is not supported for judge+open-ended pipeline; forcing min_turns=0."
        )
    tool_cfg = ToolConfig(
        tool_server_url=tool_server_url,
        max_turns=0 if args.no_kg_tool else args.max_turns,
        min_turns=0,
        truncate_obs_side="left",
        action_stop_tokens=(
            _action_stop_tokens_for_tools(tool_types) if not args.no_kg_tool else ""
        ),
        max_obs_length=args.max_obs_length,
        enable_mtrl=False,
        mtrl_sep=None,
    )
    tool_cfg.post_init()

    print("[tools-eval] Loading model via ModelService + vLLM...")
    ms = ModelService(model_cfg, tool_cfg)
    ms.load_model()
    print("[tools-eval] Model loaded successfully")

    # -------------------- 构造 prompts -------------------- #
    adapter = spec["adapter"]
    max_new = args.max_new_tokens if args.max_new_tokens is not None else spec["max_new_tokens"]

    if max_new < 512:
        print(f"[tools-eval] Warning: max_new_tokens={max_new} is too small for open-ended long answer.")
        print(f"[tools-eval] Increasing to 512 for open-ended generation.")
        max_new = 512

    prompts: List[str] = []
    golds: List[str] = []
    options_list: List[Dict[str, str]] = []
    questions: List[str] = []
    contexts: List[str] = []

    print("[tools-eval] Preparing prompts...")
    for ex in examples:
        mcq_p, g, opt = adapter(ex)
        q, ctx = _extract_question_context_from_mcq_prompt(mcq_p)
        open_base = _build_open_ended_prompt(q, ctx)
        if args.no_kg_tool:
            wrapped = build_open_ended_no_tool_user_prompt(open_base)
        else:
            wrapped = build_open_ended_tool_user_prompt(
                open_base,
                force_tool_use=force_tool_use,
                tool_types=tool_types,
            )
        prompts.append(wrapped)
        golds.append(g)
        options_list.append(opt)
        questions.append(q)
        contexts.append(ctx)

    # -------------------- 评测循环（带工具） -------------------- #
    rows: List[Dict[str, Any]] = []
    correct = 0
    total = 0

    try:
        for start in range(0, len(prompts), args.batch_size):
            bp = prompts[start : start + args.batch_size]
            be = examples[start : start + args.batch_size]
            bg = golds[start : start + args.batch_size]
            bo = options_list[start : start + args.batch_size]
            bq = questions[start : start + args.batch_size]
            bc = contexts[start : start + args.batch_size]

            import asyncio

            async def process_answerer_batch(prompts_in: List[str]) -> List[Dict[str, Any]]:
                async def process_single(prompt: str) -> Dict[str, Any]:
                    def _used_any_tool_tag(text: str) -> bool:
                        t = text or ""
                        if _contains_tool(tool_types, "kg_search") and TOOL_KG_TAG_RE.search(t):
                            return True
                        if _contains_tool(tool_types, "tavily_search") and (
                            TOOL_SEARCH_TAG_RE.search(t) or TOOL_TAVILY_TAG_RE.search(t)
                        ):
                            return True
                        return False

                    if args.no_kg_tool:
                        body: Dict[str, Any] = {
                            "model": model_dir_resolved,
                            "messages": [
                                {"role": "system", "content": OPEN_ENDED_NO_KG_SYSTEM_PROMPT},
                                {"role": "user", "content": prompt},
                            ],
                            "max_tokens": max_new,
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "stop": [],
                            "skip_tool_loop": True,
                        }
                        resp = await ms.chat_completions_async(body)
                        last_out = resp["choices"][0]["message"]["content"]
                        return {
                            "output": last_out,
                            "attempt_count": 1,
                            "used_any_tool": False,
                        }

                    retries = max(0, int(args.tool_call_retries))
                    last_out = ""
                    used_any = False
                    attempt_count = 0
                    current_prompt = prompt

                    for attempt in range(retries + 1):
                        attempt_count = attempt + 1
                        body = {
                            "model": model_dir_resolved,
                            "messages": [
                                {"role": "system", "content": system_prompt_eval},
                                {"role": "user", "content": current_prompt},
                            ],
                            "max_tokens": max_new,
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "stop": [],
                        }
                        resp = await ms.chat_completions_async(body)
                        last_out = resp["choices"][0]["message"]["content"]
                        used_any = _used_any_tool_tag(last_out)
                        if (not force_tool_use) or used_any:
                            break
                        hint_parts: List[str] = []
                        if _contains_tool(tool_types, "tavily_search"):
                            hint_parts.append("<search>...</search> or <tavily_search>...</tavily_search>")
                        if _contains_tool(tool_types, "kg_search"):
                            hint_parts.append("<kg_search>...</kg_search>")
                        tools_hint = " and/or ".join(hint_parts) if hint_parts else "tool"
                        current_prompt = (
                            prompt
                            + "\n\nIMPORTANT: You did not call tools in the previous attempt. "
                            + f"In this attempt you MUST first emit one real {tools_hint} call "
                            + "(with concrete English keywords), then continue with reasoning and Conclusion:."
                        )

                    return {
                        "output": last_out,
                        "attempt_count": attempt_count,
                        "used_any_tool": used_any,
                    }

                return await asyncio.gather(*[process_single(p) for p in prompts_in])

            async def process_simple_batch(
                prompts_in: List[str],
                system_content: str,
                max_tokens: int,
                *,
                judge_mode: bool = False,
            ) -> List[str]:
                async def one(p: str) -> str:
                    body: Dict[str, Any] = {
                        "model": model_dir_resolved,
                        "messages": [
                            {"role": "system", "content": system_content},
                            {"role": "user", "content": p},
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "stop": [],
                    }
                    if judge_mode:
                        # 绕过 generate_with_tools：否则 stop=\n 会当作“工具轮未完成”并误调 tool server
                        body["skip_tool_loop"] = True
                        body["stop"] = ["\n"]
                    resp = await ms.chat_completions_async(body)
                    return resp["choices"][0]["message"]["content"]

                return await asyncio.gather(*[one(p) for p in prompts_in])

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            out_items = loop.run_until_complete(process_answerer_batch(bp))
            outs = [x["output"] for x in out_items]

            judge_prompts_batch: List[str] = []
            for q, ctx, opt, cand in zip(bq, bc, bo, outs):
                judge_prompts_batch.append(
                    _build_judge_prompt(
                        question=q,
                        context=ctx,
                        options_dict=opt,
                        candidate_answer=cand,
                        no_kg_tool=bool(args.no_kg_tool),
                    )
                )

            # Judge only after the answerer/tool service has been closed. Even when
            # both model IDs are equal, sharing this ModelService can leak tool stop
            # tokens into mapping and violates the fixed independent mapper protocol.
            judge_outs = [""] * len(judge_prompts_batch)

            for ex, prompt, out_item, out, gold, opt, judge_out, judge_prompt in zip(
                be, bp, out_items, outs, bg, bo, judge_outs, judge_prompts_batch
            ):
                pred = _parse_judge_letter(judge_out, opt)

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
                        "tool_call_attempts": out_item["attempt_count"],
                        "kg_search_calls": len(TOOL_KG_TAG_RE.findall(out or "")),
                        "search_calls": len(TOOL_SEARCH_TAG_RE.findall(out or "")),
                        "tavily_search_calls": len(TOOL_TAVILY_TAG_RE.findall(out or "")),
                        "used_any_tool": bool(out_item["used_any_tool"]),
                        "judge_prompt": judge_prompt,
                        "judge_raw_output": judge_out,
                        "judge_model": args.model_dir,
                        "options": opt,
                        "pred": pred,
                        "gold": gold_norm if gold_norm else None,
                        "correct": bool(ok) if countable else None,
                        "original_example": ex,
                    }
                )

            if (start // args.batch_size + 1) % 20 == 0:
                print(f"[tools-eval] Processed {min(start + args.batch_size, len(prompts))}/{len(prompts)} samples")

    finally:
        try:
            import asyncio

            asyncio.run(ms.close())
        except Exception:
            pass
        if tool_proc is not None:
            tool_proc.terminate()
            try:
                tool_proc.wait(timeout=5)
            except Exception:
                tool_proc.kill()

    judge_model_arg = args.model_dir if args.judge_model.strip().lower() == "same" else args.judge_model
    judge_model_resolved = resolve_model_dir(judge_model_arg)
    answer_cache_path: Optional[Path] = None
    # Always reload a clean no-tool judge, including Base-answerer runs where the
    # answerer and judge happen to use the same checkpoint.
    if judge_model_resolved:
        requested_output = Path(args.out_jsonl)
        answer_cache_path = requested_output.with_name(
            f"{requested_output.stem}.answers.jsonl"
        )
        answer_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with answer_cache_path.open("w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "__summary__": {
                            "task": args.task,
                            "answer_model": args.model_dir,
                            "judge_model": args.model_dir,
                            "answer_cache": True,
                            "num_samples": len(rows),
                        }
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[tools-eval] Cached answerer outputs before remap: {answer_cache_path}")
        print(
            f"[tools-eval] Remapping {len(rows)} cached answers with fixed judge: "
            f"{judge_model_resolved}"
        )
        judge_model_cfg = ModelConfig(
            model=judge_model_resolved,
            gpu_memory_utilization=float(args.judge_gpu_memory_utilization),
            tensor_parallel_size=int(args.tensor_parallel_size),
            trust_remote_code=True,
            num_models=1,
            max_model_len=int(args.max_model_len),
            enforce_eager=bool(args.enforce_eager),
        )
        judge_tool_cfg = ToolConfig(
            tool_server_url="http://127.0.0.1:1/get_observation",
            max_turns=0,
            min_turns=0,
            truncate_obs_side="left",
            action_stop_tokens="",
            max_obs_length=args.max_obs_length,
            enable_mtrl=False,
            mtrl_sep=None,
        )
        judge_tool_cfg.post_init()
        judge_ms = ModelService(judge_model_cfg, judge_tool_cfg)
        judge_ms.load_model()

        async def _run_fixed_judge_batch(prompts_in: List[str]) -> List[str]:
            async def _one(prompt: str) -> str:
                body: Dict[str, Any] = {
                    "model": judge_model_resolved,
                    "prompt": f"{JUDGE_SYSTEM_PROMPT}\n\n{prompt}",
                    "max_tokens": args.judge_max_new_tokens,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "stop": ["\n"],
                    "skip_tool_loop": True,
                }
                resp = await judge_ms.completions_async(body)
                return resp["choices"][0]["text"]

            return await asyncio.gather(*[_one(p) for p in prompts_in])

        try:
            import asyncio

            for start in range(0, len(rows), args.batch_size):
                batch_rows = rows[start : start + args.batch_size]
                judge_prompts = [str(r["judge_prompt"]) for r in batch_rows]
                judge_outputs = asyncio.run(_run_fixed_judge_batch(judge_prompts))
                for row, judge_output in zip(batch_rows, judge_outputs):
                    row["judge_raw_output"] = judge_output
                    row["judge_model"] = judge_model_arg
                    parsed = _parse_judge_letter(judge_output, row["options"])
                    row["pred"] = parsed
                    gold = row.get("gold")
                    row["correct"] = (
                        bool(parsed == gold)
                        if isinstance(gold, str) and gold in list("ABCDEFGHIJ")
                        else None
                    )
        finally:
            try:
                import asyncio

                asyncio.run(judge_ms.close())
            except Exception:
                pass

        correct = sum(1 for row in rows if row.get("correct") is True)
        total = sum(1 for row in rows if row.get("correct") is not None)

    acc = (correct / total) if total > 0 else None
    summary: Dict[str, Any] = {
        "task": args.task,
        "model_dir": args.model_dir,
        "judge_model": judge_model_arg,
        "dataset_path": ds_path,
        "dataset_name": ds_name,
        "split": args.split,
        "num_samples": len(ds),
        "num_counted": total,
        "num_correct": correct,
        "accuracy": acc,
        "using_tools": not bool(args.no_kg_tool),
        "no_kg_tool": bool(args.no_kg_tool),
        "tool_server_url": tool_server_url,
        "tool_types": tool_types,
        "judge_max_new_tokens": args.judge_max_new_tokens,
        "force_tool_use": force_tool_use,
        "max_model_len": int(args.max_model_len),
        "max_obs_length": int(args.max_obs_length),
        "max_turns": int(args.max_turns),
        "tensor_parallel_size": int(args.tensor_parallel_size),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "judge_gpu_memory_utilization": float(
            args.judge_gpu_memory_utilization
        ),
        "enforce_eager": bool(args.enforce_eager),
    }
    if answer_cache_path is not None:
        summary["answer_cache_jsonl"] = str(answer_cache_path)
    invalid_judge = sum(1 for row in rows if row.get("pred") is None)
    summary["judge_invalid_count"] = invalid_judge
    summary["judge_invalid_rate"] = invalid_judge / len(rows) if rows else None

    total_kg = sum(int(r.get("kg_search_calls", 0) or 0) for r in rows)
    total_search = sum(int(r.get("search_calls", 0) or 0) for r in rows)
    total_tavily = sum(int(r.get("tavily_search_calls", 0) or 0) for r in rows)
    samples_with_tool = sum(1 for r in rows if r.get("used_any_tool"))
    summary["tool_stats"] = {
        "samples_with_any_tool": samples_with_tool,
        "samples_with_any_tool_ratio": (samples_with_tool / len(rows)) if rows else None,
        "total_kg_search_calls": total_kg,
        "total_search_tag_calls": total_search,
        "total_tavily_search_calls": total_tavily,
    }

    out_path = args.out_jsonl
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"[tools-eval] Writing results to: {out_path}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"__summary__": summary}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n" + "=" * 60)
    print("TOOLS-AWARE EVALUATION SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
