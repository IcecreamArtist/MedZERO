#!/usr/bin/env python3
"""
Offline build: KG CSV -> dense embeddings + FAISS IndexFlatIP + text corpus pickle.

Training/tool server 侧设置:
  export KG_FAISS_DIR=/path/to/out_dir
  (或分别设置 KG_FAISS_INDEX / KG_FAISS_CORPUS / KG_FAISS_MODEL)

依赖:
  pip install faiss-cpu sentence-transformers

大 KG 可先加 KG_SEARCH_MAX_TRIPLES 做子集试验。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path


def _add_executor_train_to_path():
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def main():
    _add_executor_train_to_path()
    repo_root = Path(__file__).resolve().parents[2]

    ap = argparse.ArgumentParser(description="Build FAISS index + corpus for kg_search tool.")
    ap.add_argument(
        "--kg-csv",
        default=os.getenv(
            "KG_CSV_PATH",
            str(repo_root / "storage" / "kg" / "kg.csv"),
        ),
        help="Base KG CSV (same as KG_CSV_PATH)",
    )
    ap.add_argument(
        "--kg-extra-csv",
        default=os.getenv("KG_EXTRA_CSV_PATH", ""),
        help="Optional second CSV (same as KG_EXTRA_CSV_PATH); empty to skip",
    )
    ap.add_argument(
        "--output-dir",
        required=True,
        help="Writes kg.faiss, kg_corpus.pkl, meta.json",
    )
    ap.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="sentence-transformers model id (384-d for MiniLM)",
    )
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None, help="cuda / cpu; default auto")
    args = ap.parse_args()

    try:
        import faiss  # noqa: F401
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        print("Missing dependency:", e, file=sys.stderr)
        print("Install: pip install faiss-cpu sentence-transformers", file=sys.stderr)
        sys.exit(1)

    from verl_tool.servers.tools.kg_search import KGSearchEngine

    extra = args.kg_extra_csv.strip() or None
    source_paths = [Path(args.kg_csv)]
    if extra and Path(extra).resolve() != Path(args.kg_csv).resolve():
        source_paths.append(Path(extra))
    for source in source_paths:
        if not source.is_file():
            print(f"KG CSV not found: {source}", file=sys.stderr)
            sys.exit(2)

    device = args.device
    if device is None:
        device = "cuda" if _cuda_available() else "cpu"

    print(
        f"[build] Streaming {len(source_paths)} CSV(s) with {args.model} on {device} ...",
        flush=True,
    )
    model = SentenceTransformer(args.model, device=device)
    formatter = KGSearchEngine.__new__(KGSearchEngine)
    max_rows = int(os.getenv("KG_SEARCH_MAX_TRIPLES", "0") or 0)
    texts = []
    pending = []
    index = None
    dim = None
    n = 0

    def flush_pending():
        nonlocal index, dim
        if not pending:
            return
        emb = model.encode(
            pending,
            batch_size=args.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        emb = np.asarray(emb, dtype=np.float32, order="C")
        if index is None:
            dim = int(emb.shape[1])
            index = faiss.IndexFlatIP(dim)
        index.add(emb)
        pending.clear()

    for source in source_paths:
        print(f"[build] Reading {source} ...", flush=True)
        with source.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                text = KGSearchEngine._build_row_text(formatter, row)
                if not text:
                    continue
                texts.append(text)
                pending.append(text)
                n += 1
                if len(pending) >= args.batch_size:
                    flush_pending()
                if n % 100000 == 0:
                    print(f"[build] encoded {n:,} rows", flush=True)
                if max_rows > 0 and n >= max_rows:
                    break
        if max_rows > 0 and n >= max_rows:
            break
    flush_pending()
    if index is None or dim is None or n == 0:
        print("No valid triplets loaded; abort.", file=sys.stderr)
        sys.exit(2)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "kg.faiss"
    corpus_path = out / "kg_corpus.pkl"
    meta_path = out / "meta.json"

    faiss.write_index(index, str(index_path))
    with open(corpus_path, "wb") as f:
        pickle.dump(texts, f, protocol=4)

    meta = {
        "model_name": args.model,
        "dim": int(dim),
        "num_vectors": int(n),
        "kg_csv": args.kg_csv,
        "kg_extra_csv": extra or "",
        "index_type": "IndexFlatIP",
        "normalize_embeddings": True,
        "streaming_build": True,
        "kg_search_max_triples": max_rows,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[build] Wrote:\n  {index_path}\n  {corpus_path}\n  {meta_path}", flush=True)
    print(
        "\nTool server env:\n"
        f"  export KG_FAISS_DIR={out.resolve()}\n"
        "  (optional) export KG_FAISS_DEVICE=cuda\n"
        "Live CSV merge at query time (same embedding model):\n"
        "  export KG_FAISS_INCREMENTAL_CSV=/path/to/live_triples.csv\n"
        "  # or use KG_EXTRA_CSV_PATH; disable merge: KG_FAISS_INCREMENTAL_MERGE=0",
        flush=True,
    )


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
