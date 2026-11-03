import os
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import regex as re
from tavily import TavilyClient

from .base import BaseTool, register_tool

def resolve_tavily_api_key(explicit: Optional[str] = None) -> str:
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    env_k = os.getenv("TAVILY_API_KEY", "").strip()
    if env_k:
        return env_k
    key_file = os.getenv("TAVILY_API_KEY_FILE", "").strip()
    if key_file:
        p = Path(key_file).expanduser()
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
    raise ValueError("Tavily API key required: set TAVILY_API_KEY or TAVILY_API_KEY_FILE.")


class TavilySearchEngine:
    def __init__(self, api_key: str, max_results: int = 5, search_depth: str = "advanced"):
        self.client = TavilyClient(api_key=api_key)
        self.max_results = max_results
        self.search_depth = search_depth

    def _search_sync(self, query: str) -> Dict[str, Any]:
        return self.client.search(
            query=query,
            search_depth=self.search_depth,
            max_results=self.max_results,
        )

    async def search(self, query: str) -> Dict[str, Any]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._search_sync, query)

    @staticmethod
    def format_result(query: str, data: Dict[str, Any]) -> str:
        results = data.get("results", []) if isinstance(data, dict) else []
        if not results:
            return f"Search for '{query}' returned no results."

        lines: List[str] = []
        for i, item in enumerate(results, 1):
            title = str(item.get("title", "")).strip()
            content = str(item.get("content", "")).strip()
            url = str(item.get("url", "")).strip()
            if content:
                lines.append(f"Page {i}: {content}" if not title else f"Page {i}: {title} - {content}")
            elif title:
                lines.append(f"Page {i}: {title}")
            elif url:
                lines.append(f"Page {i}: {url}")

        if not lines:
            return f"Search for '{query}' returned no results."
        return "\n".join(lines)


@register_tool
class TavilySearchTool(BaseTool):
    tool_type = "tavily_search"

    def __init__(
        self,
        num_workers: int = 1,
        api_key: str = None,
        max_results: int = 5,
        timeout: int = 45,
        search_depth: str = "advanced",
    ):
        super().__init__(num_workers)
        api_key = resolve_tavily_api_key(api_key)

        self.engine = TavilySearchEngine(
            api_key=api_key,
            max_results=max_results,
            search_depth=search_depth,
        )
        self.timeout = timeout

    def get_usage_inst(self):
        return (
            "Use this tool to search with Tavily. "
            "Preferred format: <tavily_search>query</tavily_search>. "
            "Also supports <search>query</search>."
        )

    def parse_action(self, action: str) -> Tuple[str, bool]:
        patterns = [
            r"<tavily_search>(.*?)</tavily_search>",
            r"<search>(.*?)</search>",
            r"tavily_search:\s*([^\n]+)",
        ]
        for pat in patterns:
            m = re.findall(pat, action, re.DOTALL | re.IGNORECASE)
            if m:
                query = re.sub(r"\s+", " ", m[0]).strip()
                if query and len(query) <= 500:
                    return query, True
        return "", False

    def get_action_priority(self, action: str, extra_field: dict) -> int:
        q, ok = self.parse_action(action)
        if not ok:
            return -1
        if "<tavily_search>" in action.lower() or "tavily_search:" in action.lower():
            return 3
        if "<search>" in action.lower():
            return 1
        return 0

    async def _conduct_action_async(self, trajectory_id: str, action: str, extra_field: Dict[str, Any]):
        query, is_valid = self.parse_action(action)
        env = self.load_env(trajectory_id)

        if not is_valid:
            obs = "No valid tavily search query found. Use <tavily_search>...</tavily_search>."
            done, valid = False, False
        else:
            try:
                timeout = int((extra_field or {}).get("timeout", self.timeout))
                data = await asyncio.wait_for(self.engine.search(query), timeout=timeout)
                formatted = self.engine.format_result(query, data)
                if formatted.startswith("Search for '") and "returned no results" in formatted:
                    obs = formatted
                    valid = False
                else:
                    obs = f"Search results for '{query}':\n\n{formatted}"
                    valid = True
                done = False
            except asyncio.TimeoutError:
                obs = f"Search failed: timeout after {self.timeout}s"
                done, valid = False, False
            except Exception as e:
                obs = f"Search failed: {str(e)}"
                done, valid = False, False

        wrapped = f"<result>{obs}</result>"
        self.update_env(trajectory_id, env, query, is_valid, extra_field, wrapped)
        self.save_env(trajectory_id, env)
        return wrapped, done, valid

    async def aget_observations(self, trajectory_ids: List[str], actions: List[str], extra_fields: List[Dict[str, Any]]):
        tasks = [self._conduct_action_async(tid, act, ef) for tid, act, ef in zip(trajectory_ids, actions, extra_fields)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        obs, dones, valids = [], [], []
        for r in results:
            if isinstance(r, Exception):
                obs.append(f"Search error: {str(r)}")
                dones.append(False)
                valids.append(False)
            else:
                o, d, v = r
                obs.append(o)
                dones.append(d)
                valids.append(v)
        return obs, dones, valids

    def conduct_action(self, trajectory_id, action, extra_field):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self._conduct_action_async(trajectory_id, action, extra_field))
        finally:
            loop.close()
