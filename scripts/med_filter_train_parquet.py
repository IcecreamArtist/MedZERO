#!/usr/bin/env python3
"""Filter a medical executor train.parquet by a numeric score column (subset rows)."""
from __future__ import annotations

import argparse
import sys

import pandas as pd


def resolve_score_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred != "auto":
        if preferred not in df.columns:
            print(f"error: column {preferred!r} not in {list(df.columns)}", file=sys.stderr)
            sys.exit(2)
        return preferred
    for c in ("score", "question_score"):
        if c in df.columns:
            return c
    print("error: no score column; expected one of: score, question_score", file=sys.stderr)
    print(f"  columns: {list(df.columns)}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    p = argparse.ArgumentParser(description="Filter train.parquet by score range.")
    p.add_argument("--input", required=True, help="Input train.parquet path")
    p.add_argument("--output", required=True, help="Output train.parquet path")
    p.add_argument("--min_score", type=float, required=True)
    p.add_argument("--max_score", type=float, required=True)
    p.add_argument(
        "--score_column",
        default="auto",
        help="auto | score | question_score (default: auto-detect)",
    )
    args = p.parse_args()

    df = pd.read_parquet(args.input)
    col = resolve_score_column(df, args.score_column)
    sub = df[(df[col] >= args.min_score) & (df[col] <= args.max_score)]
    out = sub.reset_index(drop=True)
    out.to_parquet(args.output, index=False)
    print(
        f"wrote {args.output} rows={len(out)} (from {len(df)}) column={col!r} "
        f"range=[{args.min_score}, {args.max_score}]",
        file=sys.stderr,
    )
    print(args.output)


if __name__ == "__main__":
    main()
