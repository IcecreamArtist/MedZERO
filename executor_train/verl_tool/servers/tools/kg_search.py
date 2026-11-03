import heapq
import json
import math
import os
import csv
import pickle
import threading
import logging
from collections import Counter
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple, Union, Set

import regex as re

from .base import BaseTool, register_tool

logger = logging.getLogger(__name__)


def _env_truthy(name: str, default: str = "0") -> bool:
    v = (os.getenv(name, default) or "").strip().lower()
    return v in ("1", "true", "yes", "on")


class _OkapiBM25:
    """
    Okapi BM25 over a tokenized corpus (no extra dependencies).
    Interface-compatible with rank_bm25.RankBM25: __init__(corpus), get_scores(query_tokens).

    Uses an **inverted index** (term -> doc ids): each query only scores documents that
    contain at least one query term, same numeric scores as a full scan.
    """

    def __init__(
        self,
        corpus: List[List[str]],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.corpus_size = len(corpus)
        self.corpus = corpus
        self.doc_len: List[int] = []
        self.doc_freqs: List[Counter] = []
        self.idf: Dict[str, float] = {}
        # term -> list of doc indices containing that term (one entry per doc per term)
        self._postings: Dict[str, List[int]] = {}

        if not corpus:
            self.avgdl = 0.0
            return

        self.avgdl = sum(len(d) for d in corpus) / float(self.corpus_size)
        nd: Dict[str, int] = {}

        for doc_idx, document in enumerate(corpus):
            self.doc_len.append(len(document))
            frequencies = Counter(document)
            self.doc_freqs.append(frequencies)
            for w in frequencies:
                nd[w] = nd.get(w, 0) + 1
                self._postings.setdefault(w, []).append(doc_idx)

        idf_sum = 0.0
        negative_idfs: List[str] = []
        for word, freq in nd.items():
            idf = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            self.idf[word] = idf
            idf_sum += idf
            if idf < 0:
                negative_idfs.append(word)

        self.average_idf = idf_sum / len(self.idf) if self.idf else 0.0
        eps = self.epsilon * self.average_idf
        for word in negative_idfs:
            self.idf[word] = eps

    def _score_one_doc(self, idx: int, query: List[str]) -> float:
        doc_len = self.doc_len[idx]
        freqs = self.doc_freqs[idx]
        denom_norm = self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
        score = 0.0
        for q in query:
            if q not in freqs:
                continue
            dfq = freqs[q]
            idf_q = self.idf.get(q, 0.0)
            score += idf_q * (dfq * (self.k1 + 1)) / (dfq + denom_norm)
        return score

    def get_scores(self, query: List[str]) -> List[float]:
        if not self.corpus_size:
            return []
        scores = [0.0] * self.corpus_size
        if self.avgdl <= 0:
            return scores

        candidates: Set[int] = set()
        for q in query:
            lst = self._postings.get(q)
            if lst:
                candidates.update(lst)

        if not candidates:
            return scores

        for idx in candidates:
            scores[idx] = self._score_one_doc(idx, query)
        return scores

    def bm25_scored_docs(self, query: List[str]) -> List[Tuple[int, float]]:
        """(doc_idx, bm25_score) for documents containing at least one query term."""
        if not self.corpus_size or self.avgdl <= 0:
            return []
        candidates: Set[int] = set()
        for q in query:
            lst = self._postings.get(q)
            if lst:
                candidates.update(lst)
        if not candidates:
            return []
        return [(idx, self._score_one_doc(idx, query)) for idx in candidates]


class KGSearchEngine:
    """
    Knowledge-graph search over a local CSV file.

    **Retrieval priority**
    - If ``KG_FAISS_DIR`` points to a directory containing ``kg.faiss`` + ``kg_corpus.pkl``
      built by ``executor_train/scripts/build_kg_faiss_index.py``, and row count matches the
      in-memory merged triplets, use **dense FAISS** (inner product on normalized MiniLM
      embeddings by default). Set ``KG_FAISS_DISABLE=1`` to force lexical BM25/linear.
    - Otherwise: **Okapi BM25** (``KG_SEARCH_MODE=bm25``) or **linear** token overlap.

    Incremental rows (mtime-based): when ``KG_FAISS_INCREMENTAL_MERGE`` is true (default),
      ``KG_EXTRA_CSV_PATH`` or ``KG_FAISS_INCREMENTAL_CSV`` is re-read and re-embedded on change.
    """

    def __init__(
        self,
        kg_path: str,
        max_results: int = 10,
        max_text_length: int = 512,
        search_mode: Optional[str] = None,
    ) -> None:
        self._kg_path = kg_path
        self._max_results = max_results
        self._max_text_length = max_text_length

        raw_mode = (search_mode or os.getenv("KG_SEARCH_MODE", "bm25") or "bm25").strip().lower()
        if raw_mode not in ("bm25", "linear"):
            raw_mode = "bm25"
        self._search_mode = raw_mode
        self._bm25: Optional[_OkapiBM25] = None

        self._triplets: List[Dict[str, Any]] = []
        self._loaded = False
        self._lock = threading.Lock()

        # Optional dense retrieval (offline-built FAISS + corpus pickle, see scripts/build_kg_faiss_index.py)
        self._faiss_backend = False
        self._faiss_index = None  # type: ignore[assignment]
        self._faiss_corpus: List[str] = []
        self._faiss_ntotal = 0
        self._faiss_model_id: Optional[str] = None
        self._faiss_st_model = None  # lazy SentenceTransformer
        self._faiss_extra_path = ""
        self._faiss_extra_mtime_cached: Optional[float] = None
        self._faiss_inc_rows: List[Dict[str, Any]] = []
        self._faiss_inc_emb = None  # np.ndarray | None
        self._faiss_incremental_merge = False

        init_msg = (
            f"[KGSearchEngine] Initializing path={kg_path} mode={self._search_mode}"
        )
        logger.info(init_msg)
        print(init_msg, flush=True)
        self._load_kg()

    @staticmethod
    def _read_csv_triplets(path: str) -> List[Dict[str, Any]]:
        """Load non-empty rows from a KG CSV/TSV; returns [] if missing or unreadable."""
        if not path or not os.path.exists(path):
            return []
        rows: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                first_line = f.readline()
                f.seek(0)
                delimiter = "\t" if "\t" in first_line else ","
                reader = csv.DictReader(f, delimiter=delimiter)
                for row in reader:
                    if not any(v and str(v).strip() for v in row.values()):
                        continue
                    rows.append(row)
        except Exception as e:
            logger.error("[KGSearchEngine] Failed to read %s: %s", path, e, exc_info=True)
            print(f"[KGSearchEngine] Failed to read {path}: {e}", flush=True)
            return []
        return rows

    def _load_kg(self) -> None:
        """Load KG triplets: primary ``kg_path`` plus optional ``KG_EXTRA_CSV_PATH`` merge."""
        with self._lock:
            if self._loaded:
                logger.debug("KG already loaded, skipping")
                return

            log_msg = f"[KGSearchEngine] Starting to load KG primary={self._kg_path}"
            logger.info(log_msg)
            print(log_msg, flush=True)

            if _env_truthy("KG_FAISS_FAST_LOAD", "0") and self._try_init_faiss_unlocked(
                skip_triplet_alignment=True
            ):
                self._loaded = True
                self._faiss_backend = True
                self._bm25 = None
                print(
                    f"[KGSearchEngine] FAISS fast-load active; skipped base CSV materialization "
                    f"({self._faiss_ntotal} vectors).",
                    flush=True,
                )
                return

            triplets: List[Dict[str, Any]] = []
            extra_path = (os.getenv("KG_EXTRA_CSV_PATH") or "").strip()

            primary_exists = os.path.exists(self._kg_path)
            rp_primary = os.path.realpath(self._kg_path) if primary_exists else ""

            if primary_exists:
                triplets = self._read_csv_triplets(self._kg_path)
                if triplets:
                    cols_msg = f"[KGSearchEngine] Primary columns: {list(triplets[0].keys())}"
                    logger.info(cols_msg)
                    print(cols_msg, flush=True)
            else:
                warn_msg = f"[KGSearchEngine] Primary KG file not found: {self._kg_path}"
                logger.warning(warn_msg)
                print(warn_msg, flush=True)

            if extra_path and os.path.exists(extra_path):
                rp_extra = os.path.realpath(extra_path)
                if rp_extra != rp_primary:
                    extra_rows = self._read_csv_triplets(extra_path)
                    triplets.extend(extra_rows)
                    merge_msg = (
                        f"[KGSearchEngine] Merged {len(extra_rows)} rows from KG_EXTRA_CSV_PATH={extra_path}"
                    )
                    logger.info(merge_msg)
                    print(merge_msg, flush=True)
                else:
                    skip_msg = (
                        f"[KGSearchEngine] Skipping KG_EXTRA_CSV_PATH (same file as primary): {extra_path}"
                    )
                    logger.info(skip_msg)
                    print(skip_msg, flush=True)

            max_triples_env = (os.getenv("KG_SEARCH_MAX_TRIPLES") or "").strip()
            if max_triples_env.isdigit():
                cap = int(max_triples_env)
                if cap > 0 and len(triplets) > cap:
                    triplets = triplets[:cap]
                    cap_msg = f"[KGSearchEngine] Truncated to KG_SEARCH_MAX_TRIPLES={cap}"
                    logger.warning(cap_msg)
                    print(cap_msg, flush=True)

            self._triplets = triplets
            self._loaded = True
            success_msg = f"[KGSearchEngine] Total triplets in memory: {len(self._triplets)}"
            logger.info(success_msg)
            print(success_msg, flush=True)

            if self._try_init_faiss_unlocked():
                self._faiss_backend = True
                self._bm25 = None
                logger.info(
                    "[KGSearchEngine] Using FAISS dense retrieval (BM25 index skipped). "
                    "Rebuild index with executor_train/scripts/build_kg_faiss_index.py if CSV changes."
                )
                print(
                    "[KGSearchEngine] FAISS backend active (BM25 skipped).", flush=True
                )
            else:
                self._faiss_backend = False
                self._rebuild_bm25_index_unlocked()

    def _try_init_faiss_unlocked(self, skip_triplet_alignment: bool = False) -> bool:
        """Load FAISS index + corpus when KG_FAISS_DIR is set and aligned with loaded triplets."""
        if _env_truthy("KG_FAISS_DISABLE", "0"):
            return False
        d = (os.getenv("KG_FAISS_DIR") or "").strip()
        if not d:
            return False
        p = Path(d)
        ip, cp, mp = p / "kg.faiss", p / "kg_corpus.pkl", p / "meta.json"
        if not ip.is_file() or not cp.is_file():
            logger.warning(
                "[KGSearchEngine] KG_FAISS_DIR=%s but missing kg.faiss or kg_corpus.pkl; using BM25.",
                d,
            )
            return False
        # Cheap alignment check: avoid loading multi-GB index when meta row count != merged CSV rows.
        if mp.is_file():
            try:
                meta_pre = json.loads(mp.read_text(encoding="utf-8"))
                nv_pre = meta_pre.get("num_vectors")
                if (
                    not skip_triplet_alignment
                    and nv_pre is not None
                    and int(nv_pre) != len(self._triplets)
                ):
                    logger.warning(
                        "[KGSearchEngine] FAISS disabled: meta num_vectors=%s != triplets_len=%s. "
                        "Rebuild with build_kg_faiss_index.py using the same KG_CSV_PATH / KG_EXTRA_CSV_PATH as runtime.",
                        int(nv_pre),
                        len(self._triplets),
                    )
                    print(
                        f"[KGSearchEngine] FAISS skipped (meta num_vectors={int(nv_pre)} "
                        f"!= merged triplets={len(self._triplets)}); not loading index file.",
                        flush=True,
                    )
                    return False
            except (ValueError, TypeError, json.JSONDecodeError, OSError):
                pass
        try:
            import faiss  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            logger.warning(
                "[KGSearchEngine] faiss/numpy not importable; install faiss-cpu. Using BM25."
            )
            return False
        try:
            import faiss as _faiss_mod  # type: ignore

            # Prefer mmap under tight Slurm cgroup RAM (e.g. ~62GB for 4×H200 jobs).
            mmap_flag = str(os.getenv("KG_FAISS_MMAP", "1")).strip().lower() in {
                "1",
                "true",
                "yes",
                "y",
            }
            if mmap_flag and hasattr(_faiss_mod, "IO_FLAG_MMAP"):
                io_flags = int(_faiss_mod.IO_FLAG_MMAP)
                if hasattr(_faiss_mod, "IO_FLAG_READ_ONLY"):
                    io_flags |= int(_faiss_mod.IO_FLAG_READ_ONLY)
                index = _faiss_mod.read_index(str(ip), io_flags)
                logger.info("[KGSearchEngine] FAISS loaded with mmap flags=%s", io_flags)
            else:
                index = _faiss_mod.read_index(str(ip))
        except Exception as e:
            logger.warning("[KGSearchEngine] Failed to read FAISS index %s: %s", ip, e)
            return False
        try:
            with open(cp, "rb") as f:
                corpus = pickle.load(f)
        except Exception as e:
            logger.warning("[KGSearchEngine] Failed to read corpus pickle %s: %s", cp, e)
            return False
        if not isinstance(corpus, list) or not corpus:
            logger.warning("[KGSearchEngine] Invalid or empty FAISS corpus pickle.")
            return False
        triplet_mismatch = (
            not skip_triplet_alignment and index.ntotal != len(self._triplets)
        )
        if index.ntotal != len(corpus) or triplet_mismatch:
            logger.warning(
                "[KGSearchEngine] FAISS disabled: index.ntotal=%s corpus_len=%s triplets_len=%s. "
                "Rebuild with build_kg_faiss_index.py using the same merged CSV as runtime.",
                index.ntotal,
                len(corpus),
                len(self._triplets),
            )
            return False

        model_id = "sentence-transformers/all-MiniLM-L6-v2"
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                model_id = str(meta.get("model_name") or model_id)
            except Exception:
                pass

        self._faiss_index = index
        self._faiss_corpus = corpus
        self._faiss_ntotal = int(index.ntotal)
        self._faiss_model_id = model_id
        self._faiss_incremental_merge = _env_truthy("KG_FAISS_INCREMENTAL_MERGE", "1")
        inc = (os.getenv("KG_FAISS_INCREMENTAL_CSV") or os.getenv("KG_EXTRA_CSV_PATH") or "").strip()
        self._faiss_extra_path = inc if (self._faiss_incremental_merge and inc) else ""
        self._faiss_extra_mtime_cached = None
        self._faiss_inc_rows = []
        self._faiss_inc_emb = None
        return True

    def _get_sentence_encoder(self):
        if self._faiss_st_model is not None:
            return self._faiss_st_model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError(
                "sentence-transformers is required for FAISS kg_search. "
                "pip install sentence-transformers"
            ) from e
        dev = (os.getenv("KG_FAISS_DEVICE") or "cpu").strip()
        self._faiss_st_model = SentenceTransformer(self._faiss_model_id, device=dev)
        return self._faiss_st_model

    def _sync_faiss_incremental_unlocked(self) -> None:
        """Reload + re-embed incremental CSV when mtime changes (KG_EXTRA or KG_FAISS_INCREMENTAL_CSV)."""
        if not self._faiss_backend or not self._faiss_extra_path:
            return
        try:
            mtime = os.path.getmtime(self._faiss_extra_path)
        except OSError:
            return
        if (
            self._faiss_extra_mtime_cached is not None
            and abs(mtime - self._faiss_extra_mtime_cached) < 1e-6
        ):
            return
        rows = self._read_csv_triplets(self._faiss_extra_path)
        self._faiss_extra_mtime_cached = mtime
        if not rows:
            self._faiss_inc_rows = []
            self._faiss_inc_emb = None
            logger.info("[KGSearchEngine] FAISS incremental CSV empty: %s", self._faiss_extra_path)
            return
        model = self._get_sentence_encoder()
        import numpy as np

        texts = [self._build_row_text(r) for r in rows]
        emb = model.encode(
            texts,
            batch_size=int(os.getenv("KG_FAISS_ENCODE_BATCH", "64")),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self._faiss_inc_rows = rows
        self._faiss_inc_emb = np.asarray(emb, dtype=np.float32, order="C")
        logger.info(
            "[KGSearchEngine] FAISS incremental reloaded: %s rows (%s)",
            len(rows),
            self._faiss_extra_path,
        )

    def _search_faiss(self, query_text: str, max_results: int) -> List[Tuple[Dict[str, Any], float]]:
        """Dense retrieval: base FAISS IP + optional incremental dot-product."""
        self._sync_faiss_incremental_unlocked()
        model = self._get_sentence_encoder()
        import numpy as np

        q = query_text.strip()
        if not q:
            return []
        q_emb = model.encode(
            [q],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        q_emb = np.asarray(q_emb, dtype=np.float32, order="C")
        k0 = min(self._faiss_ntotal, max(max_results * 4, max_results, 8))
        D, I = self._faiss_index.search(q_emb, k0)  # type: ignore[union-attr]

        pairs: List[Tuple[Dict[str, Any], float]] = []
        seen_line: Set[str] = set()
        for score, idx in zip(D[0], I[0]):
            if int(idx) < 0:
                continue
            i = int(idx)
            if i >= self._faiss_ntotal:
                continue
            if i < len(self._triplets):
                row = dict(self._triplets[i])
                line = self._build_row_text(self._triplets[i])
            elif i < len(self._faiss_corpus):
                line = self._faiss_corpus[i]
                row = self._row_from_faiss_line(line)
            else:
                continue
            row["_faiss_source"] = "base"
            row["_faiss_line"] = line
            if line in seen_line:
                continue
            seen_line.add(line)
            pairs.append((row, float(score)))

        if self._faiss_inc_emb is not None and self._faiss_inc_emb.shape[0] > 0:
            inc_scores = (self._faiss_inc_emb @ q_emb[0].T).flatten()
            order = np.argsort(-inc_scores)[: max(max_results * 2, max_results)]
            for j in order:
                ji = int(j)
                row = dict(self._faiss_inc_rows[ji])
                line = self._build_row_text(self._faiss_inc_rows[ji])
                row["_faiss_source"] = "incremental"
                row["_faiss_line"] = line
                if line in seen_line:
                    continue
                seen_line.add(line)
                pairs.append((row, float(inc_scores[ji])))

        pairs.sort(key=lambda x: -x[1])
        return pairs[:max_results]

    def _rebuild_bm25_index_unlocked(self) -> None:
        """Build BM25 over full corpus; no-op if mode is linear."""
        self._bm25 = None
        if self._search_mode != "bm25" or not self._triplets:
            return
        tokenized_corpus: List[List[str]] = []
        for row in self._triplets:
            row_norm = self._normalize_text(self._build_row_text(row))
            toks = self._tokenize_normalized(row_norm)
            if not toks:
                toks = ["_"]
            tokenized_corpus.append(toks)
        try:
            self._bm25 = _OkapiBM25(tokenized_corpus)
            msg = f"[KGSearchEngine] BM25 index built for {len(tokenized_corpus)} documents"
            logger.info(msg)
            print(msg, flush=True)
        except Exception as e:
            logger.warning("[KGSearchEngine] BM25 build failed (%s); using linear search.", e)
            print(f"[KGSearchEngine] BM25 build failed ({e}); using linear search.", flush=True)
            self._bm25 = None
            self._search_mode = "linear"

    @staticmethod
    def _normalize_text(text: str) -> str:
        return text.lower().strip()

    @staticmethod
    def _row_from_faiss_line(line: str) -> Dict[str, Any]:
        """Recover canonical triplet fields from indexed display text."""
        match = re.match(r"^(.*?)\s+-\[(.*?)\]->\s+(.*?)$", line.strip())
        if match:
            return {
                "head": match.group(1).strip(),
                "relation": match.group(2).strip(),
                "tail": match.group(3).strip(),
            }
        return {"text": line}

    @staticmethod
    def _tokenize_normalized(norm_text: str) -> List[str]:
        """Same tokenization as legacy linear path (letters/numbers/CJK runs)."""
        if not norm_text:
            return []
        return [t for t in re.split(r"[^\p{L}\p{N}]+", norm_text) if t]

    def _build_row_text(self, row: Dict[str, Any]) -> str:
        """
        Build a human-readable text representation of a KG row.
        Try to use common KG column names; otherwise fall back to generic join.
        
        Supports multiple formats:
        - Standard: head-relation-tail
        - X/Y format: x_name-relation-y_name (for PPI networks, etc.)
        """
        # First, try standard head-relation-tail format
        head = (
            row.get("head")
            or row.get("subject")
            or row.get("entity1")
            or row.get("h")
            or ""
        )
        relation = (
            row.get("relation")
            or row.get("predicate")
            or row.get("rel")
            or row.get("r")
            or ""
        )
        tail = (
            row.get("tail")
            or row.get("object")
            or row.get("entity2")
            or row.get("t")
            or ""
        )

        # If standard format not found, try x/y format (for PPI networks)
        if not head and not tail:
            x_name = row.get("x_name") or row.get("x") or ""
            y_name = row.get("y_name") or row.get("y") or ""
            
            if x_name or y_name:
                # Use display_relation if available, otherwise relation
                rel = row.get("display_relation") or row.get("relation") or row.get("rel") or ""
                if x_name and y_name:
                    core = f"{x_name} -[{rel}]-> {y_name}".strip()
                elif x_name:
                    core = f"{x_name} -[{rel}]->".strip()
                elif y_name:
                    core = f"-[{rel}]-> {y_name}".strip()
                else:
                    core = ""
            else:
                core = ""
        else:
            # Standard format
            if head or relation or tail:
                core = f"{head} -[{relation}]-> {tail}".strip()
            else:
                core = ""

        # Collect extra fields (excluding already used ones)
        used_keys = {
            "head", "subject", "entity1", "h",
            "relation", "predicate", "rel", "r", "display_relation",
            "tail", "object", "entity2", "t",
            "x_name", "x", "y_name", "y",
            "x_index", "x_id", "x_type", "x_source",
            "y_index", "y_id", "y_type", "y_source",
            "_faiss_source",
            "_faiss_line",
        }
        
        extra_parts: List[str] = []
        for k, v in row.items():
            if k in used_keys:
                continue
            if v is None:
                continue
            v_str = str(v).strip()
            if not v_str:
                continue
            extra_parts.append(f"{k}: {v_str}")

        # If no core was built, fallback to generic join
        if not core:
            core = " | ".join(f"{k}: {v}" for k, v in row.items() if v and k not in {"x_index", "y_index"})

        if extra_parts:
            return core + " | " + " | ".join(extra_parts)
        return core

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search the KG for triplets relevant to the query.

        Returns a list of (row, score) sorted by score descending.
        """
        if not self._loaded:
            self._load_kg()

        if max_results is None:
            max_results = self._max_results

        if self._faiss_backend:
            with self._lock:
                if not query.strip() or self._faiss_ntotal <= 0:
                    return []
                return self._search_faiss(query, max_results)

        query_norm = self._normalize_text(query)
        if not query_norm or not self._triplets:
            return []

        if self._search_mode == "bm25" and self._bm25 is not None:
            return self._search_bm25(query_norm, max_results)
        return self._search_linear(query_norm, max_results)

    def _search_linear(
        self,
        query_norm: str,
        max_results: int,
    ) -> List[Tuple[Dict[str, Any], float]]:
        tokens = self._tokenize_normalized(query_norm)
        if not tokens:
            tokens = [query_norm]

        results: List[Tuple[Dict[str, Any], float]] = []
        for row in self._triplets:
            row_text = self._build_row_text(row)
            row_norm = self._normalize_text(row_text)
            if not row_norm:
                continue

            score = 0.0
            for t in tokens:
                if t in row_norm:
                    score += 1.0

            if score > 0:
                results.append((row, score))

        results.sort(key=lambda x: (-x[1], len(self._build_row_text(x[0]))))
        return results[:max_results]

    def _search_bm25(
        self,
        query_norm: str,
        max_results: int,
    ) -> List[Tuple[Dict[str, Any], float]]:
        assert self._bm25 is not None
        q_tokens = self._tokenize_normalized(query_norm)
        if not q_tokens:
            q_tokens = [query_norm]

        # BM25>0 first, then BM25==0 by shortest row text.
        pairs = self._bm25.bm25_scored_docs(q_tokens)
        n = len(self._triplets)

        def row_len(i: int) -> int:
            return len(self._build_row_text(self._triplets[i]))

        positives = [(i, float(s)) for i, s in pairs if s > 0.0]
        positives.sort(key=lambda t: (-t[1], row_len(t[0])))

        out: List[Tuple[Dict[str, Any], float]] = []
        if len(positives) >= max_results:
            for i, s in positives[:max_results]:
                out.append((self._triplets[i], s))
            return out

        positive_set = {i for i, s in pairs if s > 0.0}
        for i, s in positives:
            out.append((self._triplets[i], s))

        need = max_results - len(out)
        if need <= 0:
            return out

        if not positive_set and not pairs:
            # Query OOV: same as all BM25==0 — shortest rows first.
            smallest = heapq.nsmallest(need, range(n), key=row_len)
            for i in smallest:
                out.append((self._triplets[i], 0.0))
            return out

        zero_pool = (i for i in range(n) if i not in positive_set)
        for i in heapq.nsmallest(need, zero_pool, key=row_len):
            out.append((self._triplets[i], 0.0))
        return out

    def format_results(self, query: str, results: List[Tuple[Dict[str, Any], float]]) -> str:
        """Format search results into a readable string."""
        if not results:
            return f"No knowledge graph triplets found for query: '{query}'."

        lines: List[str] = [f"Knowledge graph search results for '{query}':"]
        for idx, (row, score) in enumerate(results, 1):
            text = self._build_row_text(row)
            text = text[: self._max_text_length]
            lines.append(f"Triplet {idx} (score={score:.2f}): {text}")

        return "\n".join(lines)


@register_tool
class KGSearchTool(BaseTool):
    """
    Knowledge-graph search tool backed by a local CSV file.

    Usage (for the LLM):
    - Use tags: <kg_search>your question here</kg_search>
    - Or code block: ```kg_search\\nyour question here\\n```
    - Or prefix: kg_search: your question here
    """

    tool_type = "kg_search"

    def __init__(
        self,
        num_workers: int = 1,
        kg_path: Optional[str] = None,
        max_results: int = 10,
        max_text_length: int = 512,
    ) -> None:
        super().__init__(num_workers)

        if kg_path is None:
            kg_path = os.getenv("KG_CSV_PATH", "")
            if not kg_path:
                raise ValueError("Set KG_CSV_PATH to the base medical knowledge-graph CSV.")

        self.kg_path = kg_path
        init_msg = f"[KGSearchTool] Initializing with KG path: {self.kg_path}"
        logger.info(init_msg)
        print(init_msg, flush=True)  # Ensure visibility during server startup
        
        self.search_engine = KGSearchEngine(
            kg_path=self.kg_path,
            max_results=max_results,
            max_text_length=max_text_length,
            search_mode=os.getenv("KG_SEARCH_MODE"),
        )
        
        success_msg = f"[KGSearchTool] Initialized successfully with {len(self.search_engine._triplets)} triplets"
        logger.info(success_msg)
        print(success_msg, flush=True)  # Ensure visibility during server startup

    def get_usage_inst(self) -> str:
        return (
            "Use this tool to search a local knowledge graph of triplets. "
            "Provide queries in <kg_search>query</kg_search> tags, "
            "```kg_search\\nquery\\n``` code blocks, or lines starting with 'kg_search:'."
        )

    # --------- parsing & priority ----------

    def parse_action(self, action: str) -> Tuple[str, bool]:
        """
        Parse the raw action string to extract the KG search query.

        Supported formats:
        - <kg_search>your query</kg_search>
        - <kg>your query</kg>
        - ```kg_search\\nyour query\\n```
        - ```kg\\nyour query\\n```
        - kg_search: your query
        """
        # 1) XML-like tags
        queries = re.findall(r"<kg_search>(.*?)</kg_search>", action, re.DOTALL)
        if not queries:
            queries = re.findall(r"<kg>(.*?)</kg>", action, re.DOTALL)

        # 2) fenced code blocks
        if not queries:
            queries = re.findall(r"```[ \t]*(?:kg_search|kg)\n(.*?)\n```", action, re.DOTALL)

        # 3) prefix form
        if not queries:
            prefix_matches = re.findall(
                r"kg_search:\s*(.*?)(?:\n|$)", action, re.IGNORECASE
            )
            if prefix_matches:
                queries = prefix_matches

        if not queries:
            return "", False

        query = queries[0].strip()
        if not query:
            return "", False

        return query, True

    def get_action_priority(self, action: str, extra_field: dict) -> int:
        """
        Return priority for this tool. Higher if explicit kg_search markers appear.
        """
        _, valid = self.parse_action(action)
        if not valid:
            return -1

        lowered = action.lower()
        if any(
            kw in lowered
            for kw in ["<kg_search>", "<kg>", "kg_search:", "```kg", "```kg_search"]
        ):
            return 2
        return 0

    # --------- tool execution ----------

    def postprocess_observation(
        self, observation: Union[str, Dict[str, Any]]
    ) -> Union[str, Dict[str, Any]]:
        """
        Optionally wrap the observation for easier parsing on the model side.
        """
        if isinstance(observation, str):
            return f"<kg_result>{observation}</kg_result>"
        elif isinstance(observation, dict):
            observation["obs"] = f"<kg_result>{observation.get('observation', '')}</kg_result>"
            return observation
        return observation

    def conduct_action(
        self, trajectory_id: str, action: str, extra_field: Dict[str, Any]
    ) -> Tuple[Union[str, Dict[str, Any]], bool, bool]:
        """
        Synchronous execution of KG search.
        """
        parsed_query, is_valid = self.parse_action(action)
        env = self.load_env(trajectory_id)

        if not is_valid:
            observation: Union[str, Dict[str, Any]] = (
                "No valid KG search query found. Please provide a query in "
                "<kg_search>query</kg_search> tags, "
                "```kg_search\\nquery\\n``` code blocks, or 'kg_search: query' format."
            )
            done = False
            valid = False
        else:
            num_triplets = len(self.search_engine._triplets)
            logger.debug(f"Searching for '{parsed_query}' in {num_triplets} triplets")

            results = self.search_engine.search(parsed_query)
            logger.debug(f"Found {len(results)} matching results")

            text = self.search_engine.format_results(parsed_query, results)
            observation = text
            done = False
            valid = True if results else False

            if not results:
                logger.debug(
                    f"No results found for query: '{parsed_query}' (total triplets: {num_triplets})"
                )

        observation = self.postprocess_observation(observation)
        
        # Ensure observation is a string
        if not isinstance(observation, str):
            observation = str(observation) if observation else ""

        self.update_env(trajectory_id, env, parsed_query, is_valid, extra_field, observation)
        self.save_env(trajectory_id, env)

        return observation, done, valid
