"""
MedBrowseComp 评测：AIM-Harvard/MedBrowseComp（多跳医学浏览 / 检索）。

数据列：prompt, gold, task_name；split 为 MedBrowseComp_50 / MedBrowseComp_605 / MedBrowseComp_CUA。

评分：规则抽取 + 归一化匹配（数值容差、NOT LISTED 等），与官方仓库中 filled50/filled121 的
规则检查思路一致；不依赖 OpenAI judge（可选后续扩展）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from datasets import load_dataset

CUR_FILE = Path(__file__).resolve()
EXECUTOR_ROOT = CUR_FILE.parents[2]
AGENT0_ROOT = EXECUTOR_ROOT.parent
if str(EXECUTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(EXECUTOR_ROOT))

from examples.test.eval_mcq_with_tools import (  # type: ignore
    TOOL_KG_TAG_RE,
    TOOL_SEARCH_TAG_RE,
    TOOL_TAVILY_TAG_RE,
    _action_stop_tokens_for_tools,
    _contains_tool,
    _normalize_tool_types,
    _open_ended_system_prompt_for_tools,
    build_open_ended_no_tool_user_prompt,
    build_open_ended_tool_user_prompt,
    find_free_port,
    preflight_tool_server_for_eval,
    resolve_model_dir,
    wait_tool_server_listen_ready,
)
from eval_service.config import ModelConfig, ToolConfig
from eval_service.model_service import ModelService

_DEFAULT_TAVILY_KEY_FILE = Path(os.environ["TAVILY_API_KEY_FILE"]) if os.environ.get("TAVILY_API_KEY_FILE") else None

MEDBROWSE_SPLITS = ("MedBrowseComp_50", "MedBrowseComp_605", "MedBrowseComp_CUA")
DATASET_ID = "AIM-Harvard/MedBrowseComp"

# 在通用 open-ended 说明上强调按题目要求格式输出（避免沿用 MCQ 的 Conclusion: 习惯）
MEDBROWSE_SYSTEM_SUFFIX = (
    "\n\nFor MedBrowseComp: follow the user's required output template exactly "
    "(e.g. INGREDIENT: NAME, COMPANY: name, DATE: …). "
    "Do not substitute a generic 'Conclusion:' line unless the problem explicitly asks for it.\n"
)

MEDBROWSE_NO_TOOL_SYSTEM = (
    "You are a medical assistant answering MedBrowseComp items using only parametric knowledge (no tools).\n"
    "Follow the user's required output template exactly (e.g. INGREDIENT:, COMPANY:, DATE:).\n"
    "Do not fabricate retrieved evidence. Do not output only a single MCQ letter.\n"
)

# 追加在 MedBrowseComp system 末尾（与 MEDBROWSE_SYSTEM_SUFFIX 及 tavily/kg 通用 system 拼接）。
# 值：(system 追加, user 前缀)；用于消融实验，见 MedAgent0_Method.md。
MEDBROWSE_PROMPT_PROFILES: Dict[str, Tuple[str, str]] = {
    "default": ("", ""),
    "route_web_first": (
        "\nMedBrowseComp tool-routing: If the user text mentions an NCT clinical trial id, ClinicalTrials.gov, "
        "FDA approval, exclusivity or patent expiry dates, stock ticker/price, or sponsor pipeline tables, "
        "call <tavily_search> (or <search>) first with a concrete English query that includes those identifiers. "
        "Use <kg_search> mainly for generic disease–drug–symptom relations when no trial id or web table is implied.\n",
        "",
    ),
    "tavily_bias": (
        "\nWhen both web search and kg_search are enabled, perform at least one <tavily_search> (or <search>) "
        "before any <kg_search> for questions about clinical trials, regulatory milestones, market/stock data, "
        "or calendar dates tied to approvals.\n",
        "",
    ),
    "route_plus_tavily_bias": (
        "\nMedBrowseComp tool-routing: If the user text mentions an NCT id, FDA/regulatory language, exclusivity "
        "or patent dates, or stock prices, use <tavily_search> first with identifiers in the query. "
        "Use <kg_search> for generic disease–drug facts only when no web-specific table is needed. "
        "When both tools exist, prefer a successful web search before kg_search for trial- or market-style items.\n",
        "",
    ),
    "strict_citations": (
        "\nFor the final structured line(s) required by the user (e.g. INGREDIENT:, COMPANY:, DATE:), the answer "
        "must be supported by retrieved tool text. If tools return nothing on-topic, output UNKNOWN (or NOT LISTED "
        "if the rubric expects it) in the exact format requested.\n",
        "",
    ),
    "compact_queries": (
        "\nKeep each tool query short (about 3–12 meaningful English words). Include NCT######## or company "
        "names when present. Avoid issuing the same tool call with identical text more than twice.\n",
        "",
    ),
    "kg_curriculum_note": (
        "\nNote: kg_search merges a large medical graph including curriculum-generated triplets; hits may lack "
        "trial-specific tables or regulatory dates. For NCT-specific or site-specific facts, rely on web search.\n",
        "",
    ),
    "route_compact": (
        "\nMedBrowseComp: (1) For NCT/FDA/stock/exclusivity/patent-date items, web-search first with identifiers. "
        "(2) Keep tool queries short (3–12 words). (3) Do not repeat identical tool queries more than twice.\n",
        "",
    ),
    "user_reminder_web": (
        "",
        "Reminder: For this MedBrowseComp item, prefer web search for trial/regulatory/market facts before using "
        "the knowledge graph.\n\n",
    ),
}


def _strip_tool_markup(text: str) -> str:
    t = text or ""
    t = TOOL_KG_TAG_RE.sub(" ", t)
    t = TOOL_SEARCH_TAG_RE.sub(" ", t)
    t = TOOL_TAVILY_TAG_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_medbrowsecomp_answer(response: str, task_name: str) -> str:
    """从模型输出中抽取最终答案字符串（启发式，按 task_name）。"""
    raw = _strip_tool_markup(response)
    if not raw:
        return ""
    task = (task_name or "").strip()

    def _first_match(patterns: List[str], text: str) -> str:
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE | re.DOTALL)
            if m:
                return m.group(1).strip()
        return ""

    if task == "Ingredient":
        s = _first_match(
            [
                r"INGREDIENT:\s*([^\n]+)",
                r"ingredient(?:\s+is|\s+name)?\s*:\s*([^\n]+)",
            ],
            raw,
        )
        return s

    if task == "Applicant_Full_Name":
        s = _first_match(
            [
                r"COMPANY:\s*([^\n]+)",
                r"APPLICANT(?:_FULL_NAME)?\s*:\s*([^\n]+)",
            ],
            raw,
        )
        return s

    if task in ("Patent_Expire_Date_Text_prompt", "Patent_Expire_Date_Text"):
        s = _first_match(
            [
                r"(?:date|patent)\s*:\s*([^\n]+)",
                r"(?i)INGREDIENT:\s*[^\n]+\s+(\d{4})\s*$",  # year-only tail
            ],
            raw,
        )
        if s:
            return s
        # 常见自然语言日期行
        m = re.search(
            r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
            raw,
            re.IGNORECASE,
        )
        if m:
            return m.group(1).strip()
        return ""

    if task == "Exclusivity_Date":
        s = _first_match(
            [
                r"DATE:\s*([^\n]+)",
                r"exclusivity(?:\s+date)?\s*:\s*([^\n]+)",
            ],
            raw,
        )
        return s

    if task == "Open_on_Approval":
        if re.search(r"NOT\s+LISTED", raw, re.IGNORECASE):
            return "NOT LISTED"
        m = re.search(r"\b(\d+\.\d+)\b", raw)
        if m:
            return m.group(1).strip()
        m2 = re.search(r"(?:price|opening|open)\s*[:\s]+(\d+\.\d+)", raw, re.IGNORECASE)
        if m2:
            return m2.group(1).strip()
        return ""

    # 未知 task：尝试 INGREDIENT / COMPANY / DATE，否则取最后一行
    for pat in (
        r"INGREDIENT:\s*([^\n]+)",
        r"COMPANY:\s*([^\n]+)",
        r"DATE:\s*([^\n]+)",
    ):
        m = re.search(pat, raw, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _norm_text(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def scores_match(gold: str, extracted: str, task_name: str) -> bool:
    g = str(gold).strip()
    p = str(extracted).strip()
    if not g:
        return False

    if g.upper() == "NOT LISTED" or task_name == "Open_on_Approval":
        if g.upper() == "NOT LISTED" and "NOT LISTED" in p.upper():
            return True

    def _float_ok(a: str, b: str, rel_tol: float = 1e-2) -> bool:
        try:
            fa, fb = float(a), float(b)
        except ValueError:
            return False
        if fa == 0 and fb == 0:
            return True
        return abs(fa - fb) <= rel_tol * max(abs(fa), abs(fb), 1.0)

    if _float_ok(g, p):
        return True

    if _norm_text(g) == _norm_text(p):
        return True

    # 日期类：年份一致则宽松判对（题目与标注格式可能不一致）
    if task_name in ("Patent_Expire_Date_Text_prompt", "Patent_Expire_Date_Text", "Exclusivity_Date"):
        yg = re.findall(r"\d{4}", g)
        yp = re.findall(r"\d{4}", p)
        if yg and yp and yg[-1] == yp[-1]:
            return True

    # 公司 / 成分：子串（处理截断）
    if task_name in ("Applicant_Full_Name", "Ingredient"):
        gn, pn = _norm_text(g), _norm_text(p)
        if len(gn) >= 4 and (gn in pn or pn in gn):
            return True

    return False


def load_medbrowsecomp_split(split: str):
    try:
        return load_dataset(DATASET_ID, split=split)
    except Exception:
        dd = load_dataset(DATASET_ID)
        if split not in dd:
            raise KeyError(
                f"Split '{split}' not in dataset. Available: {list(dd.keys())}"
            ) from None
        return dd[split]


def _wrap_user_prompt_medbrowsecomp(
    raw_prompt: str,
    *,
    no_kg_tool: bool,
    force_tool_use: bool,
    tool_types: str,
    user_prefix: str = "",
) -> str:
    """将 HF 的 prompt 包进与 executor 评测一致的工具说明（无 Conclusion 强制）。"""
    core = (
        "=== MedBrowseComp item ===\n"
        "Answer exactly in the format the text below requires.\n\n"
        f"{raw_prompt.strip()}\n"
    )
    if no_kg_tool:
        body = build_open_ended_no_tool_user_prompt(core).replace(
            "Write a long-form answer in natural language, then finish with a line starting with exactly 'Conclusion:'.\n",
            "Answer using the structured format required in the MedBrowseComp prompt below (no need for a generic Conclusion: line).\n",
        )
    else:
        body = build_open_ended_tool_user_prompt(core, force_tool_use, tool_types).replace(
            "End with a line starting with exactly 'Conclusion:' summarizing your final decision.\n",
            "End with the required structured line(s) from the problem (e.g. INGREDIENT:, COMPANY:).\n",
        )
    up = (user_prefix or "").strip()
    if up:
        return up + "\n\n" + body
    return body


def main() -> None:
    ap = argparse.ArgumentParser(description="MedBrowseComp evaluation with verl_tool + vLLM")
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument(
        "--split",
        type=str,
        default="MedBrowseComp_50",
        choices=list(MEDBROWSE_SPLITS),
        help="HF config / split name",
    )
    ap.add_argument("--out_jsonl", type=str, required=True)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--max_samples", type=int, default=-1)
    ap.add_argument("--tool_workers", type=int, default=8)
    ap.add_argument(
        "--tool_types",
        type=str,
        default=os.getenv("EVAL_TOOL_TYPES", "tavily_search"),
    )
    ap.add_argument("--tavily_api_key", type=str, default=os.getenv("TAVILY_API_KEY", ""))
    ap.add_argument(
        "--tavily_api_key_file",
        type=str,
        default="",
    )
    ap.add_argument("--max_turns", type=int, default=8)
    ap.add_argument("--max_obs_length", type=int, default=1536)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=int(os.getenv("EVAL_TENSOR_PARALLEL_SIZE", "1")),
        help="vLLM tensor parallel size；需与 CUDA_VISIBLE_DEVICES 中可见 GPU 数一致或可整除。",
    )
    ap.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=float(os.getenv("EVAL_GPU_MEMORY_UTILIZATION", "0.32")),
        help="vLLM --gpu-memory-utilization",
    )
    ap.add_argument("--force_tool_use", action="store_true")
    ap.add_argument("--no_force_tool_use", action="store_true")
    ap.add_argument("--tool_call_retries", type=int, default=2)
    ap.add_argument("--tool_server_url", type=str, default=None)
    ap.add_argument("--strict_preflight", action="store_true")
    ap.add_argument("--no_kg_tool", action="store_true")
    ap.add_argument(
        "--prompt_profile",
        type=str,
        default="default",
        choices=sorted(MEDBROWSE_PROMPT_PROFILES.keys()),
        help="MedBrowseComp 追加 system/user 提示消融（见 MedAgent0_Method.md）。",
    )
    args = ap.parse_args()

    if args.no_kg_tool:
        tool_types = "none"
        force_tool_use = False
        print("[medbrowsecomp] Mode: no tools (baseline)")
    else:
        tool_types = _normalize_tool_types(args.tool_types)
        force_tool_use = not args.no_force_tool_use
        if args.force_tool_use:
            force_tool_use = True
        print(f"[medbrowsecomp] tool_types={tool_types} force_tool_use={force_tool_use}")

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

    print(f"[medbrowsecomp] Loading {DATASET_ID} split={args.split}")
    ds = load_medbrowsecomp_split(args.split)
    print(f"[medbrowsecomp] rows={len(ds)}")
    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))
        print(f"[medbrowsecomp] limited to {len(ds)}")

    examples = [ds[i] for i in range(len(ds))]

    tool_proc = None
    if args.no_kg_tool:
        tool_server_url = "http://127.0.0.1:1/get_observation"
    elif args.tool_server_url:
        tool_server_url = args.tool_server_url
        print(f"[medbrowsecomp] external tool server: {tool_server_url}")
    else:
        host = "127.0.0.1"
        port = find_free_port()
        tool_server_url = f"http://{host}:{port}/get_observation"
        env = os.environ.copy()
        existing_py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{EXECUTOR_ROOT}:{existing_py_path}" if existing_py_path else str(EXECUTOR_ROOT)
        kg_csv = (env.get("KG_CSV_PATH") or "").strip()
        if not kg_csv:
            for p in (
                EXECUTOR_ROOT.parent / "storage" / "kg" / "kg.csv",
            ):
                if p.is_file():
                    env["KG_CSV_PATH"] = str(p)
                    print(f"[medbrowsecomp] KG_CSV_PATH -> {p}")
                    break
        if _contains_tool(tool_types, "tavily_search"):
            tk = _resolve_tavily_key()
            if not tk:
                raise ValueError(
                    "tavily_search requires TAVILY_API_KEY or --tavily_api_key."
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
        print(f"[medbrowsecomp] starting tool server: {' '.join(cmd)}")
        tool_proc = subprocess.Popen(cmd, env=env)
        # kg_search BM25 全量建索引常需 2–5+ 分钟，默认 180s 不够会导致评测在 /health 就绪前退出。
        _health_wait = int(os.getenv("EVAL_TOOL_SERVER_HEALTH_WAIT_SEC", "1200"))
        wait_tool_server_listen_ready(tool_server_url, max_wait_sec=_health_wait)
        print(f"[medbrowsecomp] tool server ready {tool_server_url} (health wait={_health_wait}s)")

    if not args.no_kg_tool:
        try:
            preflight_tool_server_for_eval(tool_server_url, tool_types)
            print("[medbrowsecomp] preflight ok")
        except Exception as e:
            if args.strict_preflight:
                raise
            print(f"[medbrowsecomp] preflight warning: {e}")

    model_dir_resolved = resolve_model_dir(args.model_dir)
    prof = (args.prompt_profile or "default").strip()
    if prof not in MEDBROWSE_PROMPT_PROFILES:
        raise ValueError(f"unknown prompt_profile={prof!r}")
    prof_sys, prof_user = MEDBROWSE_PROMPT_PROFILES[prof]
    system_prompt_eval = ""
    if not args.no_kg_tool:
        system_prompt_eval = (
            _open_ended_system_prompt_for_tools(tool_types) + MEDBROWSE_SYSTEM_SUFFIX + prof_sys
        )

    model_cfg = ModelConfig(
        model=model_dir_resolved,
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        tensor_parallel_size=int(args.tensor_parallel_size),
        trust_remote_code=True,
        num_models=1,
        max_model_len=int(args.max_model_len),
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

    ms = ModelService(model_cfg, tool_cfg)
    ms.load_model()

    prompts: List[str] = []
    golds: List[str] = []
    task_names: List[str] = []
    for ex in examples:
        prompts.append(
            _wrap_user_prompt_medbrowsecomp(
                str(ex.get("prompt", "")),
                no_kg_tool=bool(args.no_kg_tool),
                force_tool_use=force_tool_use,
                tool_types=tool_types,
                user_prefix=prof_user,
            )
        )
        golds.append(str(ex.get("gold", "")))
        task_names.append(str(ex.get("task_name", "")))

    rows: List[Dict[str, Any]] = []
    correct_by_task: Dict[str, int] = defaultdict(int)
    total_by_task: Dict[str, int] = defaultdict(int)
    correct = 0
    total = 0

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
                        {
                            "role": "system",
                            "content": MEDBROWSE_NO_TOOL_SYSTEM,
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": args.max_new_tokens,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "stop": [],
                    "skip_tool_loop": True,
                }
                resp = await ms.chat_completions_async(body)
                last_out = resp["choices"][0]["message"]["content"]
                return {"output": last_out, "attempt_count": 1, "used_any_tool": False}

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
                    "max_tokens": args.max_new_tokens,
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
                    hint_parts.append("<search>...</search>")
                if _contains_tool(tool_types, "kg_search"):
                    hint_parts.append("<kg_search>...</kg_search>")
                tools_hint = " and/or ".join(hint_parts) if hint_parts else "tool"
                current_prompt = (
                    prompt
                    + "\n\nIMPORTANT: You did not call tools. You MUST emit a real "
                    + f"{tools_hint} call first, then answer with the required format.\n"
                )
            return {
                "output": last_out,
                "attempt_count": attempt_count,
                "used_any_tool": used_any,
            }

        return await asyncio.gather(*[process_single(p) for p in prompts_in])

    try:
        for start in range(0, len(prompts), args.batch_size):
            bp = prompts[start : start + args.batch_size]
            be = examples[start : start + args.batch_size]
            bg = golds[start : start + args.batch_size]
            bt = task_names[start : start + args.batch_size]

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            out_items = loop.run_until_complete(process_answerer_batch(bp))

            for ex, prompt, out_item, gold, tname in zip(be, bp, out_items, bg, bt):
                raw_out = out_item["output"]
                extracted = extract_medbrowsecomp_answer(raw_out, tname)
                ok = scores_match(gold, extracted, tname)
                total += 1
                total_by_task[tname] += 1
                if ok:
                    correct += 1
                    correct_by_task[tname] += 1
                rows.append(
                    {
                        "benchmark": "MedBrowseComp",
                        "split": args.split,
                        "task_name": tname,
                        "prompt": prompt,
                        "raw_output": raw_out,
                        "extracted": extracted,
                        "gold": gold,
                        "correct": ok,
                        "tool_call_attempts": out_item["attempt_count"],
                        "used_any_tool": out_item["used_any_tool"],
                        "kg_search_calls": len(TOOL_KG_TAG_RE.findall(raw_out or "")),
                        "search_calls": len(TOOL_SEARCH_TAG_RE.findall(raw_out or "")),
                        "tavily_search_calls": len(TOOL_TAVILY_TAG_RE.findall(raw_out or "")),
                        "original_example": ex,
                    }
                )
    finally:
        try:
            asyncio.run(ms.close())
        except Exception:
            pass
        if tool_proc is not None:
            tool_proc.terminate()
            try:
                tool_proc.wait(timeout=5)
            except Exception:
                tool_proc.kill()

    acc = correct / total if total else 0.0
    per_task_acc = {
        k: (correct_by_task[k] / total_by_task[k] if total_by_task[k] else None)
        for k in sorted(total_by_task.keys())
    }
    summary: Dict[str, Any] = {
        "benchmark": "MedBrowseComp",
        "dataset": DATASET_ID,
        "split": args.split,
        "model_dir": args.model_dir,
        "num_samples": len(rows),
        "num_correct": correct,
        "accuracy": acc,
        "accuracy_by_task_name": per_task_acc,
        "using_tools": not args.no_kg_tool,
        "tool_types": tool_types,
        "prompt_profile": prof,
        "max_obs_length": int(args.max_obs_length),
        "max_new_tokens": args.max_new_tokens,
        "max_turns": args.max_turns,
        "max_model_len": args.max_model_len,
        "tensor_parallel_size": int(args.tensor_parallel_size),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
    }

    out_path = args.out_jsonl
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"__summary__": summary}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
