#!/usr/bin/env python
"""
Test script for the KGSearchTool.

This script tests the KG search functionality and prints detailed results.

Usage:
1. Start the tool server:
   python -m verl_tool.servers.serve --tool_type kg_search --host 0.0.0.0 --port 5000

2. Run the test:
   python -m verl_tool.servers.tests.test_kg_search_tool kg_search --url=http://localhost:5000/get_observation
   
   Or test with specific queries:
   python -m verl_tool.servers.tests.test_kg_search_tool search --url=http://localhost:5000/get_observation --query="TP53"

3. Local speed benchmark (no HTTP server; uses KGSearchEngine directly):
   cd reasoner_train && python -m verl_tool.servers.tests.test_kg_search_tool bench \\
       --kg_path=/path/to/kg.csv --repeat=20

   Or:  KG_CSV_PATH=... python -m verl_tool.servers.tests.test_kg_search_tool bench
"""

import json
import os
import time
import requests
import fire
import logging
from typing import Dict, Any, List, Optional

from verl_tool.servers.tools.kg_search import KGSearchEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def test_kg_search(
    url: str = None,
    trajectory_id: str = "test-kg-search-001",
) -> bool:
    """Basic tests for KG search tool with protein-related queries."""
    
    if url is None:
        url = "http://localhost:5000/get_observation"
    
    print("\n" + "="*80)
    print("KG Search Tool Test Suite")
    print("="*80 + "\n")
    
    # Test queries based on the PPI format (protein names)
    test_cases = [
        ("TP53", "Search for TP53 protein interactions"),
        ("PHYHIP", "Search for PHYHIP protein"),
        ("protein_protein", "Search for protein-protein interactions"),
        ("KIF15", "Search for KIF15 interactions"),
        ("NCBI", "Search for NCBI source entries"),
    ]
    
    for i, (query, description) in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"Test {i}: {description}")
        print(f"Query: {query}")
        print(f"{'='*80}")
        
        action = f"<kg_search>{query}</kg_search>"
        result = _send_test_request(url, f"{trajectory_id}-{i}", action, f"Test {i}")
        
        # Extract and print the observation more clearly
        if "observations" in result and result["observations"]:
            obs = result["observations"][0]
            print(f"\n📊 Search Result:")
            print("-" * 80)
            # Debug: print raw observation first
            print(f"[DEBUG] Raw observation (length={len(obs)}): {repr(obs[:100])}")
            
            # Remove <kg_result> tags for cleaner output
            if isinstance(obs, str):
                if obs.startswith("<kg_result>") and obs.endswith("</kg_result>"):
                    obs = obs[11:-12]  # Remove tags
                elif obs.startswith("<kg_result>"):
                    # Handle case where tag might not be closed properly
                    obs = obs[11:]
            
            print(f"[DEBUG] Processed observation: {repr(obs[:200])}")
            print("\n" + obs if obs else "[Empty observation]")
            print("-" * 80)
        else:
            print("⚠️  No observation returned")
            print(f"[DEBUG] Full result keys: {result.keys()}")
            if "observations" in result:
                print(f"[DEBUG] Observations value: {result['observations']}")
        
        print(f"Valid: {result.get('valids', [False])[0]}")
        print(f"Done: {result.get('dones', [False])[0]}")
    
    # Test different formats
    print(f"\n{'='*80}")
    print("Testing Different Input Formats")
    print(f"{'='*80}\n")
    
    format_tests = [
        ("<kg>EIF3I</kg>", "Short <kg> tag format"),
        ("```kg_search\nPI4KA\n```", "Code block format"),
        ("kg_search: SLC15A1", "Prefix format"),
    ]
    
    for i, (action, desc) in enumerate(format_tests, len(test_cases) + 1):
        print(f"\n--- Format Test: {desc} ---")
        result = _send_test_request(url, f"{trajectory_id}-{i}", action, desc)
        if "observations" in result and result["observations"]:
            obs = result["observations"][0]
            if obs.startswith("<kg_result>") and obs.endswith("</kg_result>"):
                obs = obs[11:-12]
            print(f"Result: {obs[:200]}..." if len(obs) > 200 else f"Result: {obs}")
    
    # Test invalid format
    print(f"\n{'='*80}")
    print("Testing Invalid Format (should fail gracefully)")
    print(f"{'='*80}\n")
    action = "This is just plain text without any kg_search markers"
    result = _send_test_request(url, f"{trajectory_id}-invalid", action, "Invalid Format")
    if "observations" in result and result["observations"]:
        obs = result["observations"][0]
        print(f"Response: {obs[:200]}...")
        print(f"Valid: {result.get('valids', [False])[0]} (should be False)")
    
    print(f"\n{'='*80}")
    print("All tests completed!")
    print(f"{'='*80}\n")
    
    return True


def search(
    url: str = None,
    query: str = "TP53",
    trajectory_id: str = "custom-search",
) -> bool:
    """Search for a specific query in the knowledge graph.
    
    Args:
        url: Tool server URL (default: http://localhost:5000/get_observation)
        query: Search query string
        trajectory_id: Trajectory ID for this search
    """
    if url is None:
        url = "http://localhost:5000/get_observation"
    
    print(f"\n🔍 Searching KG for: '{query}'")
    print("="*80)
    
    action = f"<kg_search>{query}</kg_search>"
    result = _send_test_request(url, trajectory_id, action, f"Custom search: {query}")
    
    if "observations" in result and result["observations"]:
        obs = result["observations"][0]
        
        # Debug output
        print(f"[DEBUG] Raw observation: {repr(obs[:200])}")
        
        # Remove tags for cleaner output
        if isinstance(obs, str):
            if obs.startswith("<kg_result>") and obs.endswith("</kg_result>"):
                obs = obs[11:-12]
            elif obs.startswith("<kg_result>"):
                obs = obs[11:]
        
        print("\n📊 Search Results:")
        print("="*80)
        print(obs if obs else "[Empty observation]")
        print("="*80)
        
        # Count results if available
        if obs and "Triplet" in obs:
            count = obs.count("Triplet")
            print(f"\n✅ Found {count} matching triplets")
        elif obs and "No knowledge graph triplets found" in obs:
            print("\n❌ No matching triplets found")
        elif not obs:
            print("\n⚠️  Empty observation returned")
    else:
        print("⚠️  No observation returned")
        print(f"[DEBUG] Full result: {json.dumps(result, indent=2, ensure_ascii=False)[:500]}")
    
    print(f"\nValid: {result.get('valids', [False])[0]}")
    print(f"Done: {result.get('dones', [False])[0]}")
    
    return True


def bench(
    kg_path: Optional[str] = None,
    repeat: int = 30,
    warmup: int = 2,
) -> bool:
    """
    Benchmark BM25 vs linear ``KGSearchEngine.search`` on a local CSV (full-corpus RAG).

    Does not start the HTTP tool server. Compares:

    - One-time load + BM25 index build (bm25 mode) vs load only (linear mode)
    - Mean milliseconds per ``search()`` call over ``repeat`` rounds × fixed query set

    Args:
        kg_path: CSV path (default: the ``KG_CSV_PATH`` environment variable).
        repeat: How many times to repeat the full query list (for stable timing).
        warmup: Warmup rounds before timing (not counted).
    """
    path = kg_path or os.getenv("KG_CSV_PATH") or ""
    path = os.path.expanduser(path)

    if not os.path.isfile(path):
        print(f"[bench] ERROR: KG file not found: {path}")
        return False

    # Medical-style queries (short, similar to agent kg_search usage)
    queries: List[str] = [
        "diabetes mellitus treatment guideline",
        "aspirin adverse bleeding risk",
        "hypertension elderly first line",
        "acute coronary syndrome antiplatelet",
        "chronic kidney disease stage 3 management",
        "pregnancy contraindicated medication",
        "type 2 diabetes metformin",
        "atrial fibrillation anticoagulation stroke",
        "sepsis antibiotic empirical",
        "opioid overdose naloxone",
    ]

    print("\n" + "=" * 80)
    print("KGSearchEngine local benchmark (BM25 vs linear)")
    print("=" * 80)
    print(f"KG path: {path}")
    print(f"Queries per round: {len(queries)} | repeat: {repeat} | warmup: {warmup}")
    print("=" * 80 + "\n")

    results_summary: List[Dict[str, Any]] = []

    for mode in ("bm25", "linear"):
        t0 = time.perf_counter()
        engine = KGSearchEngine(path, search_mode=mode, max_results=10)
        t_init = time.perf_counter() - t0
        n_rows = len(engine._triplets)

        for _ in range(warmup):
            for q in queries:
                engine.search(q)

        t_s0 = time.perf_counter()
        for _ in range(repeat):
            for q in queries:
                engine.search(q)
        t_search = time.perf_counter() - t_s0

        n_calls = repeat * len(queries)
        mean_ms = (t_search / n_calls) * 1000.0

        results_summary.append(
            {
                "mode": mode,
                "rows": n_rows,
                "init_sec": t_init,
                "search_total_sec": t_search,
                "n_calls": n_calls,
                "mean_ms_per_search": mean_ms,
            }
        )

        print(f"--- mode={mode} ---")
        print(f"  triplets loaded: {n_rows}")
        print(f"  init (load + index): {t_init:.3f} s")
        print(f"  search total:        {t_search:.3f} s  ({n_calls} calls)")
        print(f"  mean per search:     {mean_ms:.4f} ms")
        # Sanity: first query top score
        sample = engine.search(queries[0])
        if sample:
            top = sample[0][1]
            print(f"  sanity top score q0: {top:.6f}")
        print()

    if len(results_summary) == 2:
        a, b = results_summary[0], results_summary[1]
        # assume order bm25, linear
        if a["mean_ms_per_search"] > 0:
            speedup = b["mean_ms_per_search"] / a["mean_ms_per_search"]
            print(
                f"Ratio linear_ms / bm25_ms = {speedup:.2f}x  "
                f"(>1 means BM25 faster per query on this run)"
            )
        print()

    print("=" * 80)
    print("Benchmark done.")
    print("=" * 80 + "\n")
    return True


def _send_test_request(url: str, trajectory_id: str, action: str, test_name: str) -> Dict[str, Any]:
    """Helper to send a single request to the tool server."""
    logger.info(f"Testing {test_name} ...")
    logger.debug(f"Action: {repr(action[:100])}")
    
    payload = {
        "trajectory_ids": [trajectory_id],
        "actions": [action],
        "extra_fields": [{}],
    }
    
    try:
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        logger.info(f"Response received for {test_name}")
        
        # Debug: print full response structure
        logger.debug(f"Response keys: {list(result.keys())}")
        if "observations" in result:
            logger.debug(f"Observations count: {len(result['observations'])}")
            if result["observations"]:
                logger.debug(f"First observation type: {type(result['observations'][0])}")
                logger.debug(f"First observation preview: {repr(str(result['observations'][0])[:150])}")
        
        return result
    except requests.exceptions.RequestException as e:
        logger.error(f"Request error: {e}")
        return {"error": str(e)}
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"error": str(e)}


def main():
    """Entry point for Fire."""
    fire.Fire(
        {
            "kg_search": test_kg_search,
            "search": search,
            "bench": bench,
        }
    )


if __name__ == "__main__":
    main()
