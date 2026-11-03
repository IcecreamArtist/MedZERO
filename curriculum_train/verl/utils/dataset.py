# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
from collections import defaultdict
from io import BytesIO
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from datasets import load_dataset
from jinja2 import Template
from PIL import Image
from PIL.Image import Image as ImageObject
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from ..models.transformers.qwen2_vl import get_rope_index
from . import torch_functional as VF

import json
import random
def collate_fn(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)
    for feature in features:
        for key, value in feature.items():
            if isinstance(value, torch.Tensor):
                tensors[key].append(value)
            else:
                non_tensors[key].append(value)

    for key, value in tensors.items():
        tensors[key] = torch.stack(value, dim=0)

    for key, value in non_tensors.items():
        non_tensors[key] = np.array(value, dtype=object)

    return {**tensors, **non_tensors}



def process_image(image: Union[Dict[str, Any], ImageObject, str], min_pixels: int, max_pixels: int) -> ImageObject:
    if isinstance(image, str):
        image = Image.open(image)
    elif isinstance(image, dict):
        image = Image.open(BytesIO(image["bytes"]))
    elif isinstance(image, bytes):
        image = Image.open(BytesIO(image))

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != "RGB":
        image = image.convert("RGB")

    return image


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        prompt_key: str = "prompt",
        answer_key: str = "answer",
        image_key: str = "images",
        max_prompt_length: int = 1024,
        truncation: str = "error",
        format_prompt: Optional[str] = None,
        max_pixels: Optional[int] = None,
        min_pixels: Optional[int] = None,
        filter_overlong_prompts: bool = True,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.prompt_key = prompt_key
        self.answer_key = answer_key
        self.image_key = image_key
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.filter_overlong_prompts = filter_overlong_prompts

        if "@" in data_path:
            data_path, data_split = data_path.split("@")
        else:
            data_split = "train"

        if os.path.isdir(data_path):
            # when we use dataset builder, we should always refer to the train split
            self.dataset = load_dataset("parquet", data_dir=data_path, split="train")
        elif os.path.isfile(data_path):
            self.dataset = load_dataset("parquet", data_files=data_path, split="train")
        else:
            # load remote dataset from huggingface hub
            self.dataset = load_dataset(data_path, split=data_split)
            
        self.format_prompt = None
        if format_prompt:
            with open(format_prompt, encoding="utf-8") as f:
                self.format_prompt = f.read()

        if "questioner_format_with_persona" in self.format_prompt:
            print("load personas")
            personas_dataset = load_dataset("proj-persona/PersonaHub", "math", split="train")
            self.personas = [item['input persona'] for item in personas_dataset]
            # self.personas = self.personas.select(range(100))
        # For questioner formats (self-evolving agents), skip filtering since prompts are template-generated
        # and don't depend on dataset content. Filtering would incorrectly remove all samples.
        if self.filter_overlong_prompts and not (
            self.format_prompt and (
                "questioner_med_format" in self.format_prompt or
                "questioner_format" in self.format_prompt or
                "questioner_kg_complete_format" in self.format_prompt
            )
        ):
            self.dataset = self.dataset.filter(self._filter_overlong_prompts, desc="Filtering overlong prompts")

    def _build_messages(self, example: Dict[str, Any]) -> List[Dict[str, Any]]:
        prompt_str: str = example[self.prompt_key]
        if self.format_prompt and "questioner_kg_complete_format" in self.format_prompt:
            # 生成 question，并显式给出一次 KG 检索 query；要求模型在此处 STOP，
            # 便于外部 driver 先做 kg_search/补全，再把 <kg_result>... 回灌继续多轮。
            return [
                {
                    "role": "system",
                    "content": (
                        "You are an expert question writer.\n"
                        "Your job is to create a brand-new, non-trivial question AND then propose a KG search query "
                        "that can retrieve the key facts needed to solve it.\n\n"
                        "Output format (STRICT):\n"
                        "<question>\n"
                        "{The full problem statement on one or more lines}\n"
                        "</question>\n"
                        "<kg_search>\n"
                        "{A short query string for a knowledge-graph triplet search}\n"
                        "</kg_search>\n"
                        "STOP\n\n"
                        "Rules:\n"
                        "- Do NOT output any explanation.\n"
                        "- Do NOT output the answer.\n"
                        "- After 'STOP', output nothing else.\n"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Generate one question now, then provide one KG search query in <kg_search>...</kg_search>, "
                        "then write STOP."
                    ),
                },
            ]
        if "questioner_format_with_persona" in self.format_prompt:
            print("load personas")
            return [
                {
                    "role": "system",
                    "content": (
                        f"You are {random.choice(self.personas)}.\n"
                        "FIRST, in your private scratch-pad, think step-by-step to design a brand-new, non-trivial problem. "
                        "The problem could come from any field of mathematics, including but not limited to algebra, geometry, number theory, combinatorics, prealgebra, probability, statistics, and calculus. "
                        "Aim for a difficulty such that fewer than 30 % of advanced high-school students could solve it. "
                        "Avoid re-using textbook clichés or famous contest problems.\n"
                        "THEN, without revealing any of your private thoughts, output **exactly** the following two blocks:\n\n"
                        "<question>\n"
                        "{The full problem statement on one or more lines}\n"
                        "</question>\n\n"
                        r"\boxed{final_answer}"
                        "\n\n"
                        "Do NOT output anything else—no explanations, no extra markup."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "Generate one new, challenging reasoning question now. "
                        "Remember to format the output exactly as instructed."
                    )
                }
            ]
        if "questioner_med_format" in self.format_prompt:
            num_options = int(os.getenv("MED_NUM_OPTIONS", "10"))
            if not 2 <= num_options <= 10:
                raise ValueError("MED_NUM_OPTIONS must be between 2 and 10")
            last_letter = chr(ord("A") + num_options - 1)
            # Medical expert-level multiple-choice question generation.
            # Extended for curriculum KG stage-C:
            # - In addition to the question + answer, the model is asked to propose
            #   a small KG-style set of triplets that capture key clinical facts.
            return [
                {
                    "role": "system",
                    "content": (
                        "You are an expert clinical educator and board-exam question writer in internal medicine and critical care.\n"
                        "You will write new, high-quality, expert-level multiple-choice questions similar to major board exams.\n"
                        "\n"
                        "Each question MUST:\n"
                        "1. Describe a realistic patient with age, sex, key comorbidities, current presentation, vital signs, relevant physical exam, and key labs/imaging.\n"
                        "2. Focus on a non-trivial diagnostic or management decision where several options are plausible.\n"
                        f"3. Provide exactly {num_options} answer choices labeled (A) through ({last_letter}), each concise and mutually exclusive.\n"
                        "4. Have a single best answer.\n"
                        "\n"
                        "In addition, you MUST propose several knowledge-graph-style triplets that capture the core medical facts of the vignette.\n"
                        "\n"
                        "Triplet format (STRICT):\n"
                        "- Each line inside <triplets>...</triplets> is exactly one triplet:\n"
                        "    head,relation,tail\n"
                        "- Use short ENGLISH phrases for all three fields.\n"
                        "- Use a small, fixed relation set, for example:\n"
                        "    has_symptom, treated_with, contraindicated_with, has_risk_factor, has_lab_abnormality, has_imaging_finding\n"
                        "- The head is usually a DISEASE or CONDITION.\n"
                        "- The tail is usually a SYMPTOM, DRUG, RISK FACTOR, LAB ABNORMALITY, or IMAGING FINDING.\n"
                        "- Do NOT include meta-text, prompts, or full sentences as a whole triplet.\n"
                        "\n"
                        "Good examples of triplet lines:\n"
                        "    Acute myocardial infarction,has_symptom,crushing chest pain\n"
                        "    Acute myocardial infarction,has_risk_factor,long-standing diabetes mellitus\n"
                        "    Acute decompensated heart failure,has_symptom,orthopnea\n"
                        "    Acute decompensated heart failure,has_imaging_finding,bilateral pulmonary edema on chest X-ray\n"
                        "    Pulmonary embolism,has_risk_factor,recent prolonged immobilization\n"
                        "    COPD exacerbation,treated_with,inhaled short-acting beta-agonist\n"
                        "\n"
                        "Bad (NOT allowed) triplet lines:\n"
                        "- Full instructions or meta text such as 'Generate one new expert-level question ...'.\n"
                        "- Very long paragraphs copied directly from the vignette.\n"
                        "- Lines without exactly two commas.\n"
                        "\n"
                        "Output format (STRICT):\n"
                        "<question>\n"
                        f"{{Full clinical vignette text followed by the {num_options} answer choices (A)–({last_letter})}}\n"
                        "</question>\n"
                        "<triplets>\n"
                        "head,relation,tail\n"
                        "... (one valid triplet per line)\n"
                        "</triplets>\n"
                        "\\boxed{X}\n"
                        f"where X is the single best option letter from A to {last_letter}.\n"
                        "Do NOT output explanations or any extra markup."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Generate one new, expert-level clinical multiple-choice question now. "
                        "Then output several high-quality medical knowledge triplets in the STRICT format described above."
                    ),
                },
            ]
        if "questioner_format" in self.format_prompt:
            # print('detected questioner_format')
            return [
                {
                    "role": "system",
                    "content": (
                        "You are an expert competition-math problem setter.\n"
                        "FIRST, in your private scratch-pad, think step-by-step to design a brand-new, non-trivial problem. "
                        "The problem could come from any field of mathematics, including but not limited to algebra, geometry, number theory, combinatorics, prealgebra, probability, statistics, and calculus. "
                        "Aim for a difficulty such that fewer than 30 % of advanced high-school students could solve it. "
                        "Avoid re-using textbook clichés or famous contest problems.\n"
                        "THEN, without revealing any of your private thoughts, output **exactly** the following two blocks:\n\n"
                        "<question>\n"
                        "{The full problem statement on one or more lines}\n"
                        "</question>\n\n"
                        r"\boxed{final_answer}"
                        "\n\n"
                        "Do NOT output anything else—no explanations, no extra markup."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "Generate one new, challenging reasoning question now. "
                        "Remember to format the output exactly as instructed."
                    )
                }
            ]
        if "solver_format" in self.format_prompt:
            return [
                {
                    "role": "system", 
                    "content": r"Please reason step by step, and put your final answer within \boxed{}."
                },
                {
                    "role": "user", 
                    "content": prompt_str
                }
                ]
        if self.format_prompt:
            format_prompt = Template(self.format_prompt.strip())
            prompt_str = format_prompt.render(content=prompt_str)
        
        if self.image_key in example:
            # https://huggingface.co/docs/transformers/en/tasks/image_text_to_text
            content_list = []
            for i, content in enumerate(prompt_str.split("<image>")):
                if i != 0:
                    content_list.append({"type": "image"})

                if content:
                    content_list.append({"type": "text", "text": content})

            return [{"role": "user", "content": content_list}]
        else:
            return [{"role": "user", "content": prompt_str}]

    def _filter_overlong_prompts(self, example: Dict[str, Any]) -> bool:
        messages = self._build_messages(example)
        processing_class = self.processor if self.processor is not None else self.tokenizer
        if self.tokenizer.chat_template:
            return (
                len(processing_class.apply_chat_template(messages, add_generation_prompt=True)) <= self.max_prompt_length
            )
        else:
            return (
                len("system: " + messages[0]["content"] + '\n' + "user: " + messages[1]["content"]) <= self.max_prompt_length
            )
        

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        example: dict = self.dataset[index]
        messages = self._build_messages(example)

        if self.image_key in example:
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            raw_image_data = example.pop(self.image_key)
            images = [
                process_image(image, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
                for image in raw_image_data
            ]
            model_inputs = self.processor(images, [prompt], add_special_tokens=False, return_tensors="pt")
            input_ids = model_inputs.pop("input_ids")[0]
            attention_mask = model_inputs.pop("attention_mask")[0]
            example["multi_modal_data"] = {"image": raw_image_data}
        else:
            if self.tokenizer.chat_template:
                prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            else:
                prompt = "system: " + messages[0]["content"] + '\n' + "user: " + messages[1]["content"]
            model_inputs = self.tokenizer([prompt], add_special_tokens=False, return_tensors="pt")
            input_ids = model_inputs.pop("input_ids")[0]
            attention_mask = model_inputs.pop("attention_mask")[0]

        if self.processor is not None and self.processor.image_processor.__class__.__name__ == "Qwen2VLImageProcessor":
            # qwen2vl mrope
            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=model_inputs.get("image_grid_thw"),
                attention_mask=attention_mask,
            )  # (3, seq_length)
        else:
            position_ids = torch.clip(attention_mask.cumsum(dim=0) - 1, min=0, max=None)  # (seq_length,)

        input_ids, attention_mask, position_ids = VF.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )
        raw_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        example["input_ids"] = input_ids
        example["attention_mask"] = attention_mask
        example["position_ids"] = position_ids
        example["raw_prompt_ids"] = raw_prompt_ids

        # For medical questioner mode, ground_truth from source datasets (e.g., math answers)
        # is unrelated and only pollutes debug logs.
        if self.format_prompt and "questioner_med_format" in self.format_prompt:
            if self.answer_key in example:
                example.pop(self.answer_key)
            example["ground_truth"] = "N/A"
        else:
            example["ground_truth"] = example.pop(self.answer_key)
        return example
