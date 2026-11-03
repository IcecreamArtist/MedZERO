#!/usr/bin/env python3
"""
高并发压测 tool server（模拟训练时大量 async rollout 同时 POST /get_observation）。

用法（需先另开终端起 serve，与 executor_train 一致）:
  conda run -p ... python stress_tool_server_concurrent.py \\
    --url http://127.0.0.1:5003/get_observation \\
    --concurrent 128 --total 256 --timeout 120
"""
from __future__ import annotations

import argparse
import asyncio
import random
import time
from dataclasses import dataclass
from typing import List, Optional

import aiohttp


TAVILY_QUERIES = [
    "aspirin adverse effects",
    "metformin mechanism of action",
    "hypertension first line treatment",
    "acute myocardial infarction ECG",
    "type 2 diabetes screening",
]

KG_QUERIES = [
    "diabetes insulin glucose",
    "hypertension blood pressure",
    "aspirin antiplatelet",
    "pneumonia infection lung",
    "renal failure creatinine",
]


def _action(i: int, tavily_ratio: float) -> str:
    if random.random() < tavily_ratio:
        q = random.choice(TAVILY_QUERIES)
        return f"<tavily_search>{q} stress#{i}</tavily_search>"
    q = random.choice(KG_QUERIES)
    return f"<kg_search>{q} stress#{i}</kg_search>"


@dataclass
class OneResult:
    ok: bool
    status: int
    latency_s: float
    err: Optional[str] = None


async def _one(
    session: aiohttp.ClientSession,
    url: str,
    i: int,
    tavily_ratio: float,
    timeout: float,
) -> OneResult:
    payload = {
        "trajectory_ids": [f"stress-{i}-{time.time_ns()}"],
        "actions": [_action(i, tavily_ratio)],
        "extra_fields": [{}],
    }
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            _ = await resp.read()
            dt = time.perf_counter() - t0
            if resp.status != 200:
                return OneResult(False, resp.status, dt, f"HTTP {resp.status}")
            return OneResult(True, resp.status, dt, None)
    except asyncio.TimeoutError:
        dt = time.perf_counter() - t0
        return OneResult(False, 0, dt, "TimeoutError")
    except aiohttp.ClientError as e:
        dt = time.perf_counter() - t0
        return OneResult(False, 0, dt, repr(e))
    except Exception as e:
        dt = time.perf_counter() - t0
        return OneResult(False, 0, dt, repr(e))


async def run_stress(
    url: str,
    concurrent: int,
    total: int,
    timeout: float,
    tavily_ratio: float,
) -> List[OneResult]:
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
    async with aiohttp.ClientSession(connector=connector) as session:
        sem = asyncio.Semaphore(concurrent)

        async def bounded(i: int) -> OneResult:
            async with sem:
                return await _one(session, url, i, tavily_ratio, timeout)

        tasks = [bounded(i) for i in range(total)]
        return await asyncio.gather(*tasks)


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5003/get_observation")
    ap.add_argument("--concurrent", type=int, default=128, help="同时进行的 in-flight 请求数上限")
    ap.add_argument("--total", type=int, default=256, help="总请求数")
    ap.add_argument("--timeout", type=float, default=120.0, help="单请求客户端超时（秒），对齐 tool_call_time_out")
    ap.add_argument(
        "--tavily-ratio",
        type=float,
        default=0.65,
        help="使用 tavily 标签的比例，其余为 kg_search（模拟训练里两种工具）",
    )
    args = ap.parse_args()

    random.seed(0)
    t_wall0 = time.perf_counter()
    results = asyncio.run(
        run_stress(args.url, args.concurrent, args.total, args.timeout, args.tavily_ratio)
    )
    wall = time.perf_counter() - t_wall0

    oks = [r for r in results if r.ok]
    fails = [r for r in results if not r.ok]
    latencies = sorted(r.latency_s for r in oks)

    print("\n=== stress_tool_server_concurrent ===")
    print(f"url={args.url}")
    print(f"concurrent={args.concurrent} total={args.total} client_timeout={args.timeout}s")
    print(f"tavily_ratio={args.tavily_ratio}")
    print(f"wall_time={wall:.2f}s  throughput={args.total/wall:.2f} req/s")
    print(f"ok={len(oks)} fail={len(fails)}")

    if latencies:
        print(
            f"latency_ok (s): min={latencies[0]:.3f} p50={_percentile(latencies, 50):.3f} "
            f"p95={_percentile(latencies, 95):.3f} max={latencies[-1]:.3f}"
        )

    if fails:
        from collections import Counter

        c = Counter((r.err or "?") for r in fails)
        print("fail_reasons:", dict(c.most_common(10)))

    if fails and len(fails) <= args.total:
        # 有失败则非零退出，便于脚本化
        raise SystemExit(1)


if __name__ == "__main__":
    main()
