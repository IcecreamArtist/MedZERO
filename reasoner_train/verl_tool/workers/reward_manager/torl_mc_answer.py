"""
Multiple‑choice wrapper around ToRLRewardManager.

This reward manager is intended for MC questions where the model is
required to output the final choice letter inside <answer> tags,
for example: <answer>C</answer>.

It works as follows:
1) Decode responses and prompts exactly as in ToRLRewardManager.
2) For each response string:
   - Try to extract the last <answer>...</answer> span.
   - If found and non‑empty, replace the response string with only that
     extracted content (typically a single letter like "C").
   - Otherwise, fall back to the original full response string.
3) Delegate scoring to the original ToRLRewardManager logic
   (including torl_math.compute_score and any penalties).
"""

from __future__ import annotations

import os
import time
import json
import regex as re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from collections import defaultdict

from verl import DataProto
from verl.workers.reward_manager import register

from .reward_score.torl_math import compute_score as torl_compute_score


def _extract_last_answer_tag(text: str) -> Optional[str]:
    """
    Extract the content of the last <answer>...</answer> span in `text`.
    Returns the stripped inner content or None if no tag is found.
    """
    if not text:
        return None
    pattern = r"<answer>(.*?)</answer>"
    matches = list(re.finditer(pattern, text, re.DOTALL))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def _parse_prediction_letter(text: str) -> Optional[str]:
    """
    Parse the final MC prediction letter from the last <answer>...</answer> tag.
    Returns uppercase letter (A-J) or None when not found.
    """
    extracted = _extract_last_answer_tag(text)
    if not extracted:
        return None

    # Strictly parse single-choice letter for current 10-way MC setup.
    m = re.search(r"\b([A-Ja-j])\b", extracted)
    if not m:
        return None
    return m.group(1).upper()


@register("torl_mc_answer")
class ToRLMultiChoiceAnswerRewardManager:
    """
    A wrapper reward manager for multiple‑choice tasks.

    It mirrors the original ToRLRewardManager but first tries to extract
    a final answer from <answer>...</answer> tags and uses that as the
    response string for scoring.
    """

    name = "torl_mc_answer"

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key: str = "data_source") -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = torl_compute_score
        self.reward_fn_key = reward_fn_key
        self.step = None

        # We keep the same optional penalties as ToRLRewardManager, but with
        # all turned off by default. You can enable them via config if needed.
        self.add_format_think_penalty = False
        self.add_format_answer_penalty = False  # we already enforce <answer> tags through the prompt
        self.add_valid_action_penalty = False
        self.add_unfinished_traj_penalty = False
        self.add_no_tool_interact_penalty = False
        self.add_code_exec_penalty = False

    def add_additional_penalties(self, response: str, data_i, scores_i: dict) -> dict:
        # Copy of ToRLRewardManager.add_additional_penalties, but with some
        # knobs disabled by default. You can modify this if you want stricter
        # formatting penalties for <answer>.
        if self.add_format_think_penalty:
            match = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
            if (
                not match
                or not response.startswith("<think>")
                or response.count("<think>") != 1
                or response.count("</think>") != 1
            ):
                scores_i["score"] -= 0.5
                scores_i["think_format_penalty"] = 1
            else:
                scores_i["think_format_penalty"] = 0

        if self.add_format_answer_penalty:
            match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
            if (
                not match
                or not response.endswith("</answer>")
                or response.count("<answer>") != 1
                or response.count("</answer>") != 1
            ):
                scores_i["score"] -= 0.5
                scores_i["answer_format_penalty"] = 1
            else:
                scores_i["answer_format_penalty"] = 0

        if "turns_stats" in data_i.non_tensor_batch:
            if self.add_valid_action_penalty:
                num_turn = data_i.non_tensor_batch["turns_stats"]
                num_valid_action = data_i.non_tensor_batch["valid_action_stats"]
                if num_valid_action < num_turn:
                    scores_i["score"] -= 0.25
                    scores_i["valid_action_penalty"] = 1
                else:
                    scores_i["valid_action_penalty"] = 0

            if self.add_unfinished_traj_penalty:
                is_active = data_i.non_tensor_batch["active_mask"]
                if is_active:
                    scores_i["score"] -= 0.25
                    scores_i["unfinished_traj_penalty"] = 1
                else:
                    scores_i["unfinished_traj_penalty"] = 0

            if self.add_no_tool_interact_penalty:
                num_valid_action = data_i.non_tensor_batch["valid_action_stats"]
                if num_valid_action == 0:
                    scores_i["score"] -= 0.25
                    scores_i["no_tool_interact_penalty"] = 1
                else:
                    scores_i["no_tool_interact_penalty"] = 0

            if self.add_code_exec_penalty:
                keywords = ["ERROR:\nTraceback", "Execution timed out"]
                if any(keyword in response for keyword in keywords):
                    scores_i["score"] -= 0.25
                    scores_i["exec_error"] = 1
                else:
                    scores_i["exec_error"] = 0

        return scores_i

    def __call__(self, data: DataProto, return_dict: bool = False):
        """
        Copy of ToRLRewardManager.__call__, but with <answer> extraction
        applied to response_str before calling torl_math.compute_score.
        """
        save_record = data.meta_info.get("save_record", True)

        if not hasattr(self, "record_dir"):
            if hasattr(self, "run_id"):
                self.record_dir = (
                    Path(__file__).parent.parent.parent.parent / "verl_step_records" / self.run_id
                )
                self.record_dir.mkdir(parents=True, exist_ok=True)
            else:
                self.record_dir = (
                    Path(__file__).parent.parent.parent.parent
                    / "verl_step_records"
                    / f"torl-mc-{time.strftime('%Y-%m-%d-%H-%M-%S')}"
                )
                self.record_dir.mkdir(parents=True, exist_ok=True)

        # check the last step index
        if self.step is None:
            last_step_idx = 0
            for file in os.listdir(self.record_dir):
                if self.num_examine == 1:
                    if re.search(r"step-val-\d+\.json", file):
                        step_idx = int(file[: -len(".json")].split("-")[-1])
                        if step_idx > last_step_idx:
                            last_step_idx = step_idx
                else:
                    if re.search(r"step-\d+\.json", file):
                        step_idx = int(file[: -len(".json")].split("-")[-1])
                        if step_idx > last_step_idx:
                            last_step_idx = step_idx
            self.step = last_step_idx + 1
        if data.meta_info.get("global_step", None) is not None:
            self.step = data.meta_info["global_step"]

        # If there is rm score, we directly return rm score.
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}
        to_save_records = []

        for i in range(len(data)):
            score = {}
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            if "loss_mask" in data_item.batch:
                loss_mask = data_item.batch["loss_mask"]
                valid_response_ids_with_loss_mask = torch.where(
                    loss_mask[prompt_length : prompt_length + valid_response_length] == 1,
                    valid_response_ids,
                    self.tokenizer.pad_token_id,
                )
            else:
                valid_response_ids_with_loss_mask = valid_response_ids

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str_full = self.tokenizer.decode(
                valid_response_ids, skip_special_tokens=True
            )

            # MC extension: try to narrow response_str to the content inside <answer> tags.
            extracted = _extract_last_answer_tag(response_str_full)
            response_str = extracted if extracted is not None else response_str_full
            prediction = _parse_prediction_letter(response_str_full)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch.get(self.reward_fn_key, "unknown")
            extra_info = data_item.non_tensor_batch.get("extra_info", None)

            torl_score = self.compute_score(
                solution_str=response_str,
                ground_truth=ground_truth,
            )  # 1 or -1
            score["accuracy"] = 1 if torl_score > 0 else 0
            score["score"] = torl_score

            # add additional penalty if enabled
            score = self.add_additional_penalties(response_str_full, data_item, score)

            if score["accuracy"] > 0:
                reward_extra_info["correct_response_length"].append(valid_response_length)
            else:
                reward_extra_info["wrong_response_length"].append(valid_response_length)

            if isinstance(score, dict):
                reward = score["score"]
                for key, value in score.items():
                    reward_extra_info[key].append(value)
                if self.num_examine == 1:
                    reward = score["accuracy"]  # for validation
            else:
                if self.num_examine == 1:
                    reward = score if score > 0 else 0.0
                else:
                    reward = score

            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response_full]", response_str_full)
                print("[response_for_score]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print(f"[score]", score)

            to_save_records.append(
                {
                    "id": data_item.non_tensor_batch.get("extra_info", {}).get("id", None),
                    "data_source": data_source,
                    "prompt": self.tokenizer.decode(
                        prompt_ids[-valid_prompt_length:], skip_special_tokens=False
                    ),
                    "response": self.tokenizer.decode(
                        response_ids[:valid_response_length], skip_special_tokens=False
                    ),
                    "response_with_loss_mask": self.tokenizer.decode(
                        valid_response_ids_with_loss_mask, skip_special_tokens=False
                    )
                    if "responses_with_loss_mask" in data_item.batch
                    else None,
                    "prediction": prediction,
                    "ground_truth": ground_truth,
                    "score": score,
                    "reward": reward,
                    "tool_interact_info": data[i].non_tensor_batch.get(
                        "tool_interact_info", None
                    ),
                    "extra_info": data_item.non_tensor_batch.get("extra_info", None),
                }
            )
            if "turns_stats" in data_item.non_tensor_batch:
                to_save_records[i]["num_turn"] = data[i].non_tensor_batch["turns_stats"]
                to_save_records[i]["num_valid_action"] = data[i].non_tensor_batch[
                    "valid_action_stats"
                ]
                to_save_records[i]["is_done"] = not data[i].non_tensor_batch["active_mask"]

        if save_record:
            if self.num_examine == 1:
                temp_file = self.record_dir / f"{self.name}-step-val-{self.step}.json"
            else:
                temp_file = self.record_dir / f"{self.name}-step-{self.step}.json"
            self.step += 1
            if temp_file.exists():
                # 兼容空文件或损坏文件的情况，避免 JSONDecodeError
                if temp_file.stat().st_size > 0:
                    try:
                        with open(temp_file, "r") as f:
                            existing_records = json.load(f)
                    except json.JSONDecodeError:
                        existing_records = []
                else:
                    existing_records = []
                existing_records.extend(to_save_records)
                with open(temp_file, "w") as f:
                    json.dump(existing_records, f, indent=4)
            else:
                with open(temp_file, "w") as f:
                    json.dump(to_save_records, f, indent=4)
            print(f"Saved records to {temp_file}")

        correct_response_length_mean = (
            np.mean(reward_extra_info["correct_response_length"])
            if reward_extra_info["correct_response_length"]
            else 0.0
        )
        wrong_response_length_mean = (
            np.mean(reward_extra_info["wrong_response_length"])
            if reward_extra_info["wrong_response_length"]
            else 0.0
        )
        reward_extra_info["correct_response_length"] = [
            correct_response_length_mean
        ] * len(reward_tensor)
        reward_extra_info["wrong_response_length"] = [
            wrong_response_length_mean
        ] * len(reward_tensor)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor

