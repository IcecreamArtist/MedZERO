"""
KG-completion helpers for curriculum training.

This module adds a Dataset variant that can be selected via:

- data.dataset_type=kg_complete
- data.format_prompt=./examples/format_prompt/questioner_kg_complete.jinja

The prompt side only guarantees the model outputs:
  <question>...</question>
  <kg_search>...</kg_search>
  STOP

The actual KG retrieval / completeness check / triplet generation is expected to
be handled by an external driver (e.g. vLLM tool loop), which can then parse
the model-generated triplets and persist them using helpers in this file.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .dataset import RLHFDataset


class KGCompleteRLHFDataset(RLHFDataset):
    """
    A thin wrapper around RLHFDataset.

    Currently it relies on RLHFDataset._build_messages()'s
    "questioner_kg_complete_format" branch (implemented in dataset.py).
    """

    # NOTE: we keep it as a subclass mainly for config-level switching and future extension.
    pass


# ------------------------------ Triplet Parsing ------------------------------ #

_TRIPLET_TAG_RE = re.compile(r"<triplets>(.*?)</triplets>", re.DOTALL | re.IGNORECASE)
_TRIPLET_LINE_ARROW_RE = re.compile(r"^\s*(.*?)\s*-\[(.*?)\]->\s*(.*?)\s*$")
_QUESTION_TAG_RE = re.compile(r"<question>(.*?)</question>", re.DOTALL | re.IGNORECASE)
_KG_SEARCH_TAG_RE = re.compile(r"<kg_search>(.*?)</kg_search>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Triplet:
    head: str
    relation: str
    tail: str


def _clean_cell(text: str) -> str:
    return (text or "").strip().strip('"').strip("'")


def parse_triplets_from_text(text: str) -> List[Triplet]:
    """
    Parse model output into triplets.

    Supported formats:
    - Tagged block:
        <triplets>
        head,relation,tail
        ...
        </triplets>
    - TSV/CSV lines without tags:
        head<TAB>relation<TAB>tail
        head,relation,tail
    - Arrow lines:
        head -[relation]-> tail
    """
    if not text:
        return []

    # For curriculum-med stage-C we only trust explicitly tagged blocks.
    # If there is no <triplets>...</triplets> tag, we return [] instead of
    # trying to parse the whole output as CSV, to avoid treating the entire
    # question or instructions as fake triplets.
    m = _TRIPLET_TAG_RE.search(text)
    if m:
        text = (m.group(1) or "").strip()
    else:
        return []

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    # Drop header-like first line if it matches common header
    header_norm = re.sub(r"\s+", "", lines[0].lower())
    if header_norm in {"head,relation,tail", "subject,relation,object", "head\trelation\ttail"}:
        lines = lines[1:]

    triplets: List[Triplet] = []
    for ln in lines:
        # Arrow format
        m2 = _TRIPLET_LINE_ARROW_RE.match(ln)
        if m2:
            h, r, t = _clean_cell(m2.group(1)), _clean_cell(m2.group(2)), _clean_cell(m2.group(3))
            if h and r and t:
                triplets.append(Triplet(head=h, relation=r, tail=t))
            continue

        # Split by tab first; fallback to comma
        if "\t" in ln:
            parts = [p.strip() for p in ln.split("\t")]
        else:
            parts = [p.strip() for p in ln.split(",")]

        if len(parts) < 3:
            continue
        h, r, t = _clean_cell(parts[0]), _clean_cell(parts[1]), _clean_cell(parts[2])
        if h and r and t:
            triplets.append(Triplet(head=h, relation=r, tail=t))

    # De-dup (stable)
    seen = set()
    uniq: List[Triplet] = []
    for tr in triplets:
        key = (tr.head, tr.relation, tr.tail)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(tr)
    return uniq


def extract_question_and_kg_query(model_text: str) -> Tuple[str, str]:
    """
    Extract <question> and <kg_search> blocks from model output.
    Returns (question, kg_query). Empty strings if not found.
    """
    if not model_text:
        return "", ""
    qm = _QUESTION_TAG_RE.search(model_text)
    km = _KG_SEARCH_TAG_RE.search(model_text)
    question = (qm.group(1) or "").strip() if qm else ""
    kg_query = (km.group(1) or "").strip() if km else ""
    return question, kg_query


def is_kg_complete(kg_result_text: str, min_triplets: int = 3) -> bool:
    """
    Heuristic completeness check:
    - If the KG result contains at least `min_triplets` occurrences of 'Triplet {i}',
      consider it "complete enough".
    - If the tool returned 'No ... found', consider incomplete.
    """
    if not kg_result_text:
        return False
    lowered = kg_result_text.lower()
    if "no knowledge graph triplets found" in lowered or "kg tool not available" in lowered:
        return False
    # executor_train/verl_tool/servers/tools/kg_search.py formats as "Triplet {i} (...)"
    n = len(re.findall(r"\btriplet\s+\d+\b", lowered))
    return n >= max(1, int(min_triplets))


def build_triplet_completion_messages(question: str, kg_result_text: str) -> List[Dict[str, str]]:
    """
    Build a follow-up multi-turn message to ask the model to generate missing triplets,
    then STOP (so the driver can parse + persist).
    """
    return [
        {
            "role": "system",
            "content": (
                "You are a knowledge-graph completion assistant.\n"
                "Given a question and some KG search results, you must propose additional KG triplets "
                "that would help answer the question.\n\n"
                "Output format (STRICT):\n"
                "<triplets>\n"
                "head,relation,tail\n"
                "... (one triplet per line)\n"
                "</triplets>\n"
                "STOP\n\n"
                "Rules:\n"
                "- Do NOT output explanations.\n"
                "- Do NOT output anything outside <triplets>...</triplets> plus the final STOP line.\n"
            ),
        },
        {"role": "user", "content": f"<question>\n{question}\n</question>\n\n<kg_result>\n{kg_result_text}\n</kg_result>"},
    ]


# ------------------------------ Triplet Persist ------------------------------ #

def default_generated_triplets_dir() -> str:
    env_dir = os.getenv("KG_GENERATED_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    root = os.getenv("MEDZERO_ROOT") or os.getenv("AGENT0_ROOT")
    if not root:
        # curriculum_train/verl/utils/<this file> -> repository root
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    return os.path.abspath(os.path.join(root, "storage", "kg_generated"))


def append_triplets_csv(
    triplets: Sequence[Triplet],
    out_dir: Optional[str] = None,
    filename: str = "generated_triplets.csv",
    extra_cols: Optional[Dict[str, str]] = None,
) -> str:
    """
    Append triplets into a CSV file (head, relation, tail, ...extra columns).
    Creates file and header if not exists.
    """
    if not triplets:
        out_dir = default_generated_triplets_dir() if out_dir is None else os.path.abspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, filename)

    out_dir = default_generated_triplets_dir() if out_dir is None else os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)

    extra_cols = extra_cols or {}
    base_fields = ["head", "relation", "tail"]
    extra_fields = list(extra_cols.keys())
    fields = base_fields + extra_fields

    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not file_exists:
            writer.writeheader()

        now = datetime.utcnow().isoformat()
        for tr in triplets:
            row = {"head": tr.head, "relation": tr.relation, "tail": tr.tail}
            for k, v in extra_cols.items():
                row[k] = v
            # a small built-in field if user wants to pass it through extra_cols
            if "generated_at" in extra_cols and not row.get("generated_at"):
                row["generated_at"] = now
            writer.writerow(row)

    return path

