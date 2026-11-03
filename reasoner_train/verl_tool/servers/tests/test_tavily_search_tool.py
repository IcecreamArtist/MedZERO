#!/usr/bin/env python
import logging
import requests
import fire

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _run(url: str, action: str, name: str):
    payload = {
        "trajectory_ids": [f"tavily-test-{name}"],
        "actions": [action],
        "extra_fields": [{}],
    }
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    j = r.json()
    obs = (j.get("observations") or [""])[0]
    valid = bool((j.get("valids") or [False])[0])
    print(f"\n--- {name} ---")
    print(obs)
    print(f"valid={valid}")
    return j


def test_tavily_search(url: str = "http://127.0.0.1:5002/get_observation"):
    logger.info("Testing tavily_search with dedicated tag")
    _run(url, "<tavily_search>aspirin adverse effects</tavily_search>", "tavily_tag")

    logger.info("Testing tavily_search with generic search tag")
    _run(url, "<search>type 2 diabetes first line treatment</search>", "search_tag")
    return True


def main():
    fire.Fire({"test_tavily_search": test_tavily_search})


if __name__ == "__main__":
    main()
