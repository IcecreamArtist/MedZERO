from typing import Dict, Any

from verl.utils.dataset.rl_dataset import RLHFDataset  # type: ignore

from .rl_dataset import (
    RolloutMessagesMixin,
    VerlToolRLHFDataset,
)


SEARCH_SYSTEM_PROMPT = (
    "You are a medical assistant with access to two external tools that can help your reasoning:\n"
    "1. <kg_search>query</kg_search>: local medical knowledge graph (fast, structured triplets: diseases, drugs, adverse events, relations).\n"
    "2. <search>query</search>: web search via Tavily for broader or up‑to‑date literature and guidelines.\n"
    "Routing is NOT automatic: you choose which tag to emit. For typical USMLE‑style MCQs, prefer starting with <kg_search> "
    "on the key entities or relations in the stem; if results are empty or clearly insufficient, you may call <search> once or twice, "
    "then reason and answer.\n"
    "Your final answer MUST be a single choice letter (e.g., A, B, C, D) inside <answer> tags, e.g. <answer>C</answer>.\n"
    "Examples:\n"
    "- <kg_search>amoxicillin adverse reactions</kg_search> → read <kg_result>...</kg_result> → <answer>B</answer>.\n"
    "- If KG is weak: <search>first line therapy type 2 diabetes ADA 2024</search> → then <answer>C</answer>.\n"
    "You may call tools multiple times when needed, but must end with exactly one <answer>...</answer>."
)


class VerlToolSearchRLHFDataset(VerlToolRLHFDataset):
    """
    Same as VerlToolRLHFDataset, but for each sample it prepends a system
    message that explicitly encourages the model to use the search tools
    (tavily_search via <search> and kg_search via <kg_search>).
    """

    def _inject_search_system_message(self, messages: Any) -> Any:
        """Insert or merge a system message at the beginning of `messages`."""

        if not isinstance(messages, list) or not messages:
            # If we can't infer content type from existing messages, use plain string.
            return [{"role": "system", "content": SEARCH_SYSTEM_PROMPT}]

        first = messages[0]

        # If the first message is already system, prepend/merge.
        if isinstance(first, dict) and first.get("role") == "system":
            content = first.get("content", "")
            if isinstance(content, str):
                content = SEARCH_SYSTEM_PROMPT + "\n\n" + content
            elif isinstance(content, list):
                if content and isinstance(content[0], dict) and content[0].get("type") == "text":
                    content[0]["text"] = SEARCH_SYSTEM_PROMPT + "\n\n" + content[0]["text"]
                else:
                    content.insert(0, {"type": "text", "text": SEARCH_SYSTEM_PROMPT})
            else:
                content = SEARCH_SYSTEM_PROMPT

            first["content"] = content
            messages[0] = first
            return messages

        # Otherwise, insert a new system message at the beginning.
        # Keep content type consistent with the first message to avoid chat-template mismatch.
        first_content = first.get("content")
        if isinstance(first_content, str):
            system_msg_content: Any = SEARCH_SYSTEM_PROMPT
        else:
            system_msg_content = [{"type": "text", "text": SEARCH_SYSTEM_PROMPT}]

        system_msg: Dict[str, Any] = {"role": "system", "content": system_msg_content}
        return [system_msg] + messages

    def _build_messages(self, example: dict):
        """Make system prompt part of the real model input."""
        base_messages = super()._build_messages(example)
        return self._inject_search_system_message(base_messages)

    def _build_rollout_messages(self, example: dict):
        """Also inject the system prompt into `rollout_messages` for logging/debug."""
        base_mixin = super()._build_rollout_messages(example)
        base_messages = base_mixin.tolist()
        messages_with_system = self._inject_search_system_message(base_messages)
        return RolloutMessagesMixin(messages_with_system)
