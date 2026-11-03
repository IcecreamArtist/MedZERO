"""MedKG2 KGPRM v3 reward manager (medical_qa + KG process reward).

This file is intentionally added as an extension module only.
It registers a new reward_manager name: `medkg2_kgprm_v3`.

Usage (Hydra overrides):
  reward_model.reward_manager=medkg2_kgprm_v3
  +reward_model.reward_kwargs.kg_csv_path=...
  +reward_model.reward_kwargs.kg_weight=0.2
  ...

All implementation details (KG parsing/scoring) live under:
  executor_train/projects/medkg2_kgprm_v3/
"""

from __future__ import annotations

from collections import defaultdict
import os
from typing import Dict, Optional, Tuple

import torch

from verl import DataProto
from verl.workers.reward_manager import register

from projects.medkg2_kgprm_v3.reward.kg_process_reward_v3 import (
    get_kg_process_reward_v3,
    parse_prompt_question_and_options,
)
from projects.medkg2_kgprm_v3.reward import medical_qa


def _safe_get_prompt_text(tokenizer, item: DataProto) -> str:
    prompt_ids = item.batch["prompts"]
    prompt_length = prompt_ids.shape[-1]
    attn = item.batch["attention_mask"]
    if attn.dim() == 2:
        attn = attn[0]
    valid_prompt_length = int(attn[:prompt_length].sum().item())
    valid_prompt_ids = prompt_ids[-valid_prompt_length:]
    return tokenizer.decode(valid_prompt_ids)


@register("medkg2_kgprm_v3")
class MedKG2KGPRMV3RewardManager:
    """Composite reward:

    - Base rule reward (medical_qa) placed at last valid response token
    - KG segment reward placed at boundary tokens (Answer-Conditioned Graph Consistency)
    - Optional gating by answer format
    """

    def __init__(
        self,
        tokenizer,
        num_examine: int,
        compute_score=None,  # kept for API compatibility; we use medical_qa for medical_qa data
        reward_fn_key: str = "data_source",
        # KGPRM v3 main knobs
        kg_csv_path: str = "",
        kg_weight: float = 0.2,
        require_answer_format: bool = True,
        normalize_kg_segments: bool = True,
        missing_answer_penalty: float = -0.1,
        # v3 support-subgraph knobs
        w_semantic: float = 0.55,
        w_path: float = 0.35,
        w_diversity: float = 0.10,
        max_neighbors_per_seed: int = 64,
        max_meet_nodes: int = 64,
        min_rel_idf: float = 0.0,
        off_support_penalty_strength: float = 0.50,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = int(num_examine)
        self.reward_fn_key = str(reward_fn_key)
        if not str(kg_csv_path).strip():
            kg_csv_path = os.environ.get("KG_CSV_PATH", "")

        self.kg_weight = float(kg_weight)
        self.require_answer_format = bool(require_answer_format)
        self.normalize_kg_segments = bool(normalize_kg_segments)
        self.missing_answer_penalty = float(missing_answer_penalty)

        self.kgprm = get_kg_process_reward_v3(
            kg_csv_path=str(kg_csv_path),
            w_semantic=float(w_semantic),
            w_path=float(w_path),
            w_diversity=float(w_diversity),
            max_neighbors_per_seed=int(max_neighbors_per_seed),
            max_meet_nodes=int(max_meet_nodes),
            min_rel_idf=float(min_rel_idf),
            off_support_penalty_strength=float(off_support_penalty_strength),
        )

    @staticmethod
    def _extract_answer_letter(solution_str: str) -> Optional[str]:
        pred = medical_qa.extract_answer(solution_str)
        if pred is None:
            return None
        pred = str(pred).strip().upper()
        if len(pred) == 1 and "A" <= pred <= "J":
            return pred
        return None

    @staticmethod
    def _answer_text_from_prompt_options(prompt_text: str, pred_letter: Optional[str]) -> Tuple[Optional[str], Dict[str, str], str]:
        q_text, options = parse_prompt_question_and_options(prompt_text)
        if pred_letter and pred_letter in options:
            return options[pred_letter], options, q_text
        return None, options, q_text

    def __call__(self, data: DataProto, return_dict: bool = False):
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources: Dict[str, int] = {}

        for i in range(len(data)):
            item = data[i]

            prompt_ids = item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            response_ids = item.batch["responses"]

            attn = item.batch["attention_mask"]
            if attn.dim() == 2:
                attn = attn[0]

            valid_prompt_length = int(attn[:prompt_length].sum().item())
            valid_response_length = int(attn[prompt_length:].sum().item())
            if valid_response_length <= 0:
                continue

            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            valid_response_ids = response_ids[:valid_response_length]

            full_ids = torch.cat((valid_prompt_ids, valid_response_ids))
            full_text = self.tokenizer.decode(full_ids)

            ground_truth = item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = item.non_tensor_batch.get(self.reward_fn_key, "unknown")

            # ===== base rule reward (medical QA) =====
            base_score = float(medical_qa.compute_score(solution_str=full_text, ground_truth=ground_truth))
            reward_tensor[i, valid_response_length - 1] += base_score
            reward_extra_info["base_score"].append(base_score)

            # ===== KG reward v3 (ACGC) =====
            pred_letter = self._extract_answer_letter(full_text)
            format_ok = pred_letter is not None

            if (not self.require_answer_format) or format_ok:
                prompt_text = _safe_get_prompt_text(self.tokenizer, item)
                answer_text, _opts, q_text = self._answer_text_from_prompt_options(prompt_text, pred_letter)
                if not answer_text:
                    answer_text = full_text

                seg_scores = self.kgprm.score_segments(
                    full_text,
                    question_text=q_text,
                    answer_text=answer_text,
                )

                boundaries = self.kgprm.token_boundaries_from_response_ids(
                    tokenizer=self.tokenizer,
                    prompt_ids=valid_prompt_ids.tolist(),
                    response_ids=valid_response_ids.tolist(),
                )

                denom = max(len(boundaries), 1) if self.normalize_kg_segments else 1
                added = 0.0
                for seg_idx, tok_idx in boundaries:
                    if 0 <= tok_idx < valid_response_length and 0 <= seg_idx < len(seg_scores):
                        v = self.kg_weight * float(seg_scores[seg_idx]) / float(denom)
                        reward_tensor[i, tok_idx] += v
                        added += float(v)
                reward_extra_info["kg_added"].append(added)
            else:
                reward_tensor[i, valid_response_length - 1] += float(self.missing_answer_penalty)
                reward_extra_info["kg_added"].append(float(self.missing_answer_penalty))

            # ===== optional printing =====
            already_print_data_sources.setdefault(str(data_source), 0)
            if already_print_data_sources[str(data_source)] < self.num_examine:
                already_print_data_sources[str(data_source)] += 1
                print("================================")
                print(f"data_source={data_source}")
                print(f"ground_truth={ground_truth}")
                print(f"base_score={base_score}")
                print(f"pred_letter={pred_letter}")
                print(full_text)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        return reward_tensor
