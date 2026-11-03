#!/usr/bin/env python
"""
快速测试 ModelService 的 tool 调用功能。

用法：
  python examples/test/test_model_service_tools.py \
    --model_dir /path/to/model \
    --tool_server_url http://127.0.0.1:30150/get_observation
"""

import argparse
import sys
from pathlib import Path

# 添加 reasoner_train 到路径
CUR_FILE = Path(__file__).resolve()
REASONER_ROOT = CUR_FILE.parents[2]
if str(REASONER_ROOT) not in sys.path:
    sys.path.insert(0, str(REASONER_ROOT))

from eval_service.model_service import ModelService
from eval_service.config import ModelConfig, ToolConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="模型目录路径",
    )
    ap.add_argument(
        "--tool_server_url",
        type=str,
        default="http://127.0.0.1:30150/get_observation",
        help="Tool server URL",
    )
    ap.add_argument(
        "--max_turns",
        type=int,
        default=2,
        help="最大工具调用轮数（测试用，不需要太多）",
    )
    args = ap.parse_args()

    print(f"Testing ModelService with tool server: {args.tool_server_url}")
    print("=" * 60)

    # 初始化 ModelService
    model_cfg = ModelConfig(
        model=args.model_dir,
        gpu_memory_utilization=0.35,
        tensor_parallel_size=1,
        trust_remote_code=True,
        num_models=1,
        max_model_len=4096,
    )
    tool_cfg = ToolConfig(
        tool_server_url=args.tool_server_url,
        max_turns=args.max_turns,
        truncate_obs_side="left",
        action_stop_tokens="</search>,</kg_search>",
        max_obs_length=512,
        enable_mtrl=False,
        mtrl_sep=None,
    )
    tool_cfg.post_init()

    print("[test] Loading ModelService...")
    ms = ModelService(model_cfg, tool_cfg)
    
    try:
        print("[test] Loading model (this may take a while)...")
        ms.load_model()
        print("[test] ✓ Model loaded")

        # 测试 1: 直接调用 tool server（同步）
        print("\n--- Test 1: Direct sync tool server call ---")
        try:
            result = ms.call_tool_server(
                trajectory_ids=["test_1"],
                actions=["<kg_search>hypertension</kg_search>"],
                finish=[False],
            )
            print(f"✓ Sync call succeeded")
            print(f"  Observations: {len(result.get('observations', []))}")
            print(f"  Valids: {result.get('valids', [])}")
            if result.get('observations'):
                obs = result['observations'][0]
                if isinstance(obs, str):
                    print(f"  First 200 chars: {obs[:200]}...")
        except Exception as e:
            print(f"✗ Sync call failed: {e}")
            import traceback
            traceback.print_exc()

        # 测试 2: 多次调用（模拟实际使用）
        print("\n--- Test 2: Multiple sync calls ---")
        for i in range(3):
            try:
                result = ms.call_tool_server(
                    trajectory_ids=[f"test_2_{i}"],
                    actions=[f"<kg_search>diabetes treatment {i}</kg_search>"],
                    finish=[False],
                )
                print(f"  Call {i+1}: {'✓' if result.get('valids', [False])[0] else '✗'}")
            except Exception as e:
                print(f"  Call {i+1}: ✗ {e}")

        # 测试 3: 使用 chat_completions（会触发异步调用）
        print("\n--- Test 3: chat_completions with tool call (async) ---")
        try:
            body = {
                "model": args.model_dir,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a medical assistant. You can use <kg_search>query</kg_search> to search the knowledge graph.",
                    },
                    {
                        "role": "user",
                        "content": "What are the symptoms of heart failure? Use kg_search to find out.",
                    },
                ],
                "max_tokens": 200,
                "temperature": 0.0,
            }
            print("[test] Calling chat_completions (this may take a while)...")
            result = ms.chat_completions(body)
            print(f"✓ chat_completions succeeded")
            print(f"  Response length: {len(result.get('choices', [{}])[0].get('message', {}).get('content', ''))}")
            content = result.get('choices', [{}])[0].get('message', {}).get('content', '')
            print(f"  First 300 chars: {content[:300]}...")
        except Exception as e:
            print(f"✗ chat_completions failed: {e}")
            import traceback
            traceback.print_exc()

        # 测试 4: 多次 chat_completions 调用
        print("\n--- Test 4: Multiple chat_completions calls ---")
        for i in range(2):
            try:
                body = {
                    "model": args.model_dir,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a medical assistant. You can use <kg_search>query</kg_search> to search the knowledge graph.",
                        },
                        {
                            "role": "user",
                            "content": f"Test question {i+1}: What is hypertension?",
                        },
                    ],
                    "max_tokens": 100,
                    "temperature": 0.0,
                }
                print(f"[test] Call {i+1}/2...")
                result = ms.chat_completions(body)
                print(f"  Call {i+1}: ✓")
            except Exception as e:
                print(f"  Call {i+1}: ✗ {e}")

        print("\n" + "=" * 60)
        print("✓ All tests completed!")
        print("=" * 60)

    finally:
        print("\n[test] Cleaning up...")
        try:
            import asyncio
            asyncio.run(ms.close())
        except Exception as e:
            print(f"[test] Error during cleanup: {e}")
        print("[test] Done")


if __name__ == "__main__":
    main()
