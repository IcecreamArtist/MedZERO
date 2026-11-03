"""
FAISS 主索引 + 增量 CSV（mtime 触发重载）合并行为的单元测试。

依赖: faiss-cpu, sentence-transformers（未安装时整模块 skip）。

运行（在 reasoner_train 目录、已激活对应 conda）:
  pytest verl_tool/servers/tests/test_kg_faiss_merge_unit.py -q

可选集成（需先起 kg_search serve 并 export KG_FAISS_DIR）:
  python -m verl_tool.servers.serve --tool_type kg_search --host 0.0.0.0 --port 5005
  python -m verl_tool.servers.tests.test_kg_search_tool kg_search --url=http://127.0.0.1:5005/get_observation
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXECUTOR_TRAIN_ROOT = Path(__file__).resolve().parents[3]
BUILD_SCRIPT = EXECUTOR_TRAIN_ROOT / "scripts" / "build_kg_faiss_index.py"


def _have_faiss_st():
    try:
        import faiss  # noqa: F401
        from sentence_transformers import SentenceTransformer  # noqa: F401
    except ImportError:
        return False
    return True


skip_no_faiss = pytest.mark.skipif(
    not _have_faiss_st(),
    reason="requires faiss-cpu and sentence-transformers",
)


@skip_no_faiss
def test_faiss_incremental_merge_after_mtime_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_csv = tmp_path / "base.csv"
    inc_csv = tmp_path / "incremental.csv"
    faiss_dir = tmp_path / "faiss_out"
    unique = "RareDrugXYZmerge123"

    base_csv.write_text(
        "head,relation,tail\n"
        "Aspirin,treats,Headache\n"
        "Metformin,treats,Diabetes\n",
        encoding="utf-8",
    )
    inc_csv.write_text("head,relation,tail\n", encoding="utf-8")

    env = os.environ.copy()
    env.pop("KG_FAISS_DISABLE", None)
    env["PYTHONPATH"] = str(EXECUTOR_TRAIN_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--kg-csv",
            str(base_csv),
            "--output-dir",
            str(faiss_dir),
            "--model",
            "sentence-transformers/all-MiniLM-L6-v2",
            "--device",
            "cpu",
        ],
        cwd=str(EXECUTOR_TRAIN_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    monkeypatch.delenv("KG_FAISS_DISABLE", raising=False)
    monkeypatch.setenv("KG_FAISS_DIR", str(faiss_dir))
    monkeypatch.setenv("KG_FAISS_DEVICE", "cpu")
    monkeypatch.setenv("KG_FAISS_INCREMENTAL_MERGE", "1")
    monkeypatch.setenv("KG_EXTRA_CSV_PATH", str(inc_csv))
    monkeypatch.delenv("KG_FAISS_INCREMENTAL_CSV", raising=False)

    from verl_tool.servers.tools.kg_search import KGSearchEngine

    engine = KGSearchEngine(kg_path=str(base_csv), max_results=10, max_text_length=512)
    assert engine._faiss_backend is True

    before = engine.search(unique, max_results=5)
    assert not any(unique in str(r[0].get("_faiss_line", "")) for r in before)

    with open(inc_csv, "a", encoding="utf-8") as f:
        f.write(f"{unique},cures,RareDiseaseABC\n")

    after = engine.search(unique, max_results=5)
    assert after, "expected at least one hit after incremental append"
    inc_hits = [r for r in after if r[0].get("_faiss_source") == "incremental"]
    assert inc_hits, f"expected incremental source in {after!r}"

    base_hits = engine.search("Aspirin", max_results=3)
    assert any(r[0].get("_faiss_source") == "base" for r in base_hits)
