#!/usr/bin/env python3
"""Read eval_mcq_suite.py outputs: first line is {\"__summary__\": {...}}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "paths",
        nargs="+",
        help="JSONL files produced by eval_mcq_suite.py (or a directory of *.jsonl)",
    )
    args = ap.parse_args()

    files: list[Path] = []
    for p in args.paths:
        path = Path(p)
        if path.is_dir():
            files.extend(sorted(path.glob("*.jsonl")))
        else:
            files.append(path)

    rows = []
    for fp in files:
        if not fp.is_file():
            print(f"missing: {fp}", file=sys.stderr)
            continue
        with fp.open("r", encoding="utf-8") as f:
            first = f.readline()
        if not first.strip():
            continue
        try:
            obj = json.loads(first)
        except json.JSONDecodeError:
            print(f"skip (no json first line): {fp}", file=sys.stderr)
            continue
        summ = obj.get("__summary__")
        if not isinstance(summ, dict):
            print(f"skip (no __summary__): {fp}", file=sys.stderr)
            continue
        summ = dict(summ)
        summ["file"] = str(fp)
        rows.append(summ)

    if not rows:
        print("No summaries found.")
        sys.exit(1)

    rows.sort(key=lambda r: str(r.get("task", "")))
    for r in rows:
        t = r.get("task", "")
        acc = r.get("accuracy")
        nc = r.get("num_counted", 0)
        nok = r.get("num_correct", 0)
        print(f"{t}\tacc={acc}\tcorrect={nok}/{nc}\t{r.get('file')}")

    accs = [r["accuracy"] for r in rows if r.get("accuracy") is not None]
    if accs:
        print(f"\nmean_accuracy_over_tasks\t{sum(accs) / len(accs):.6f}\t(n={len(accs)})")


if __name__ == "__main__":
    main()
