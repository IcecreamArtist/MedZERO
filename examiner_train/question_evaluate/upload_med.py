import argparse
import csv
import json
import os
import random
import sys

from datasets import Dataset


def _extract_triplet_rows(datas):
    rows = []
    for item in datas:
        trs = item.get("triplets")
        if not isinstance(trs, list):
            continue
        for t in trs:
            if not isinstance(t, dict):
                continue
            h, r, tail = t.get("head"), t.get("relation"), t.get("tail")
            if h is None or r is None or tail is None:
                continue
            rows.append(
                {"head": str(h), "relation": str(r), "tail": str(tail), "source": "data_curation"}
            )
    return rows


def _triplet_key(row):
    return row["head"], row["relation"], row["tail"]


def _read_existing_triplet_keys(out_csv: str):
    seen = set()
    if os.path.isfile(out_csv) and os.path.getsize(out_csv) > 0:
        with open(out_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seen.add(
                    (r.get("head", ""), r.get("relation", ""), r.get("tail", ""))
                )
    return seen


def _deduplicate_triplet_rows(rows, seen=None):
    seen = set() if seen is None else set(seen)
    to_write = []
    for r in rows:
        k = _triplet_key(r)
        if k in seen:
            continue
        seen.add(k)
        to_write.append(r)
    return to_write


def _append_triplet_rows(rows, out_csv: str) -> int:
    if not out_csv or not rows:
        return 0
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fieldnames = ["head", "relation", "tail", "source"]
    to_write = _deduplicate_triplet_rows(
        rows, _read_existing_triplet_keys(out_csv)
    )
    if not to_write:
        return 0
    new_file = not (os.path.isfile(out_csv) and os.path.getsize(out_csv) > 0)
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        w.writerows(to_write)
    print(
        f"[upload_med] Appended {len(to_write)} triplet row(s) -> {out_csv}",
        file=sys.stderr,
    )
    return len(to_write)


def _append_data_curation_triplets_from_eval_json(datas, out_csv: str) -> int:
    """
    Append valid, deduplicated data-curation triplets to the persistent extra KG.
    """
    return _append_triplet_rows(_extract_triplet_rows(datas), out_csv)


def _random_size_matched_rows(all_datas, admitted_datas, out_csv: str, seed: int):
    """Sample as many new triplets as frontier admission would add this round."""
    existing = _read_existing_triplet_keys(out_csv)
    frontier_rows = _deduplicate_triplet_rows(
        _extract_triplet_rows(admitted_datas), existing
    )
    pool_rows = _deduplicate_triplet_rows(_extract_triplet_rows(all_datas), existing)
    keep_n = min(len(frontier_rows), len(pool_rows))
    if keep_n == 0:
        return []
    return random.Random(seed).sample(pool_rows, keep_n)


def _is_admitted(item, min_score: float, max_score: float) -> bool:
    """Return whether an evaluated item belongs to the persistent frontier band."""
    if not item.get("answer"):
        return False
    try:
        score = float(item.get("score", 0.0))
    except (TypeError, ValueError):
        return False
    return min_score <= score <= max_score


try:
    STORAGE_PATH = os.environ["STORAGE_PATH"]
    print(f"STORAGE_PATH is: {STORAGE_PATH}", file=sys.stderr)
except KeyError:
    print("Error: STORAGE_PATH environment variable not set.", file=sys.stderr)
    sys.exit(1)


parser = argparse.ArgumentParser(description="Upload curated medical MCQ data to parquet.")
parser.add_argument("--max_score", type=float, default=0.7)
parser.add_argument("--min_score", type=float, default=0.3)
parser.add_argument("--experiment_name", type=str, default="qwen3_4b_reasoner_medical_v1")
parser.add_argument(
    "--triplet_admission_mode",
    choices=("frontier", "all", "none", "random"),
    default=os.environ.get("MED_TRIPLET_ADMISSION_MODE", "frontier"),
    help=(
        "Which evaluated items may persist triplets: frontier (default, score band only), "
        "all (ablation), none (no persistence), or random (frontier-size matched)."
    ),
)
parser.add_argument(
    "--triplet_random_seed",
    type=int,
    default=int(os.environ.get("MED_TRIPLET_RANDOM_SEED", "0")),
    help="Seed for random size-matched triplet persistence.",
)
args = parser.parse_args()

datas = []

# 这里默认最多 8 个 worker，与原始 upload 逻辑保持兼容
for i in range(8):
    file_path = f"{STORAGE_PATH}/generated_question/{args.experiment_name}_{i}_results.json"
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
            datas.extend(data)
    except FileNotFoundError:
        print(f"Warning: File {file_path} not found, skipping.", file=sys.stderr)
        continue

admitted_datas = [
    data for data in datas if _is_admitted(data, args.min_score, args.max_score)
]

_triplet_out = (os.environ.get("KG_DATA_CURATION_EXTRA_TRIPLETS_CSV") or "").strip()
if _triplet_out and args.triplet_admission_mode != "none":
    if args.triplet_admission_mode == "random":
        random_rows = _random_size_matched_rows(
            datas, admitted_datas, _triplet_out, args.triplet_random_seed
        )
        _append_triplet_rows(random_rows, _triplet_out)
        eligible_count = len(random_rows)
    else:
        triplet_source = (
            admitted_datas if args.triplet_admission_mode == "frontier" else datas
        )
        _append_data_curation_triplets_from_eval_json(triplet_source, _triplet_out)
        eligible_count = len(triplet_source)
    print(
        f"[upload_med] triplet_admission_mode={args.triplet_admission_mode}; "
        f"eligible_items_or_rows={eligible_count}/{len(datas)}; "
        f"random_seed={args.triplet_random_seed}",
        file=sys.stderr,
    )

print("Cleaning up temporary JSON files...", file=sys.stderr)
for i in range(8):
    file_path = f"{STORAGE_PATH}/generated_question/{args.experiment_name}_{i}_results.json"
    try:
        os.remove(file_path)
    except FileNotFoundError:
        pass

# 将 question / answer / score 映射为 problem / answer / score
filtered_datas = [
    {
        "problem": data.get("question", ""),
        "answer": data.get("answer", ""),
        "score": data.get("score", 0.0),
    }
    for data in admitted_datas
]

print(f"Filtered down to {len(filtered_datas)} samples.", file=sys.stderr)

if filtered_datas:
    train_dataset = Dataset.from_list(filtered_datas)

    save_dir = f"{STORAGE_PATH}/generated_question/{args.experiment_name}"
    os.makedirs(save_dir, exist_ok=True)

    save_path = f"{save_dir}/train.parquet"

    train_dataset.to_parquet(save_path)

    print(save_path)
else:
    print("Warning: No data to save after filtering.", file=sys.stderr)

