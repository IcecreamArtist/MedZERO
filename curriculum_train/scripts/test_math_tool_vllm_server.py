#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数学 curriculum 工具链自检：TCP 探测、HTTP 可达性、与 curriculum_reward 相同方式的 /hello 冒烟。

前置（smoke 需要服务已加载模型）:
  cd .../curriculum_train
  conda activate curriculum-new
  export CUDA_VISIBLE_DEVICES=0   # 任选一张空闲卡
  export VLLM_USE_V1=0            # 与 start.sh 默认一致（可选）
  python vllm_service_init/start_vllm_server_tool.py \\
    --port 5020 --model_path Qwen/Qwen3-4B-Base --gpu_mem_util 0.25

另开终端:
  python scripts/test_math_tool_vllm_server.py probe --port 5020
  python scripts/test_math_tool_vllm_server.py smoke --port 5020 --timeout 300

环境变量与训练一致:
  AGENT0_CURRICULUM_TOOL_HOST, AGENT0_MATH_VLLM_PORT0 / AGENT0_CURRICULUM_TOOL_BASE_PORT
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
import time

import requests

os.environ.setdefault("NO_PROXY", "0.0.0.0,127.0.0.1,localhost")


def tcp_open(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def cmd_probe(args: argparse.Namespace) -> int:
    host = args.host
    for port in args.ports:
        ok = tcp_open(host, port, timeout=args.tcp_timeout)
        print(f"[probe] TCP {host}:{port} -> {'OK' if ok else 'closed'}")
        if not ok:
            continue
        try:
            r = requests.get(
                f"http://{host}:{port}/__no_such_route_agent0_test__",
                timeout=(5, 10),
            )
        except requests.RequestException as e:
            print(f"[probe] HTTP on {port}: request error: {e}")
            continue
        print(f"[probe] HTTP {port}: status={r.status_code} (404 expected if Flask up)")
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    host = args.host
    port = args.ports[0]
    if not tcp_open(host, port, timeout=args.tcp_timeout):
        print(f"[smoke] {host}:{port} 不可连，请先启动 start_vllm_server_tool.py", file=sys.stderr)
        return 2

    payload = [
        {
            "question": "Compute 17 + 25. Put the final answer in \\boxed{}.",
            "answer": "42",
        }
    ]
    tmp = tempfile.NamedTemporaryFile(
        prefix="agent0_tool_smoke_",
        suffix=".json",
        delete=False,
        dir=args.temp_dir or None,
    )
    tmp_path = tmp.name
    tmp.close()
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        abs_path = os.path.abspath(tmp_path)
        url = f"http://{host}:{port}/hello"
        print(f"[smoke] POST-equivalent GET {url} params name={abs_path}")
        print(f"[smoke] read timeout = {args.timeout}s (单题冒烟，远小于整批 reward)")
        t0 = time.perf_counter()
        r = requests.get(
            url,
            params={"name": abs_path},
            timeout=(30.0, float(args.timeout)),
        )
        dt = time.perf_counter() - t0
        print(f"[smoke] HTTP {r.status_code} in {dt:.1f}s")
        try:
            print(f"[smoke] body: {r.json()}")
        except Exception:
            print(f"[smoke] body (text): {r.text[:500]}")
        out = abs_path.replace(".json", "_results.json")
        if os.path.isfile(out):
            with open(out, encoding="utf-8") as f:
                data = json.load(f)
            print(f"[smoke] results file OK, len={len(data)}")
            print(f"[smoke] first item keys: {list(data[0].keys()) if data else []}")
        else:
            print(f"[smoke] WARN: missing {out}", file=sys.stderr)
            return 1
        return 0 if r.ok else 1
    except requests.Timeout as e:
        print(f"[smoke] TIMEOUT: {e}", file=sys.stderr)
        print(
            "[smoke] 若 TCP 通但一直超时：检查本机 sandbox 8080 是否可达（代码工具会 POST）；"
            "或 vLLM 首次编译/生成过慢。",
            file=sys.stderr,
        )
        return 3
    except requests.RequestException as e:
        print(f"[smoke] request failed: {e}", file=sys.stderr)
        return 4
    finally:
        for p in (tmp_path, tmp_path.replace(".json", "_results.json")):
            try:
                if os.path.isfile(p):
                    os.unlink(p)
            except OSError:
                pass


def _parse_ports(s: str) -> list[int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return [int(p) for p in parts]


def main() -> int:
    host = os.environ.get("AGENT0_CURRICULUM_TOOL_HOST", "127.0.0.1")
    p0 = int(
        os.environ.get(
            "AGENT0_MATH_VLLM_PORT0",
            os.environ.get("AGENT0_CURRICULUM_TOOL_BASE_PORT", "5020"),
        )
    )
    p1 = int(os.environ.get("AGENT0_MATH_VLLM_PORT1", str(p0 + 1)))
    default_ports = f"{p0},{p1}"

    ap = argparse.ArgumentParser(description="Test math tool vLLM Flask server (curriculum)")
    ap.add_argument("--host", default=host, help="default from AGENT0_CURRICULUM_TOOL_HOST")
    ap.add_argument(
        "--ports",
        default=default_ports,
        help="comma-separated; default from AGENT0_MATH_VLLM_PORT0,PORT0+1",
    )
    ap.add_argument("--tcp-timeout", type=float, default=3.0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("probe", help="TCP + trivial HTTP (expect 404)")
    sp.set_defaults(func=cmd_probe)

    ss = sub.add_parser("smoke", help="one /hello job like curriculum_reward (needs running server)")
    ss.add_argument("--port", type=int, default=None, help="override first port only")
    ss.add_argument("--timeout", type=float, default=300.0, help="HTTP read timeout seconds")
    ss.add_argument("--temp-dir", default="", help="where to put temp json (default: system temp)")
    ss.set_defaults(func=cmd_smoke)

    args = ap.parse_args()
    if args.cmd == "smoke" and getattr(args, "port", None) is not None:
        args.ports = [args.port]
    else:
        args.ports = _parse_ports(args.ports)
    if args.cmd == "smoke" and not args.temp_dir:
        args.temp_dir = None

    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
