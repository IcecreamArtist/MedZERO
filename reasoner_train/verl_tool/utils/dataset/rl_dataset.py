import io
import base64
import numpy as np
import regex as re
import time
import datasets
from verl.utils.dataset.rl_dataset import RLHFDataset
from pathlib import Path
from typing import List
from copy import deepcopy
from collections import defaultdict

def encode_image(img_path: str) -> str:
    with open(img_path, "rb") as image_file:
        encoded_bytes = base64.b64encode(image_file.read())
        encoded_str = encoded_bytes.decode("utf-8")
        return encoded_str
    
def nested_copy(obj):
    """
    Recursively copy nested objects (lists, dicts, etc.) to avoid reference issues.
    """
    if isinstance(obj, dict):
        return {k: nested_copy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [nested_copy(item) for item in obj]
    elif hasattr(obj, 'copy'):
        return obj.copy()
    else:
        return obj
    
# class RolloutMessagesMixin:
#     """Mixin class to handle rollout messages in reinforcement learning datasets.

#     This mixin provides methods to update and manage rollout messages, which are used
#     to store the conversation history and interactions during the reinforcement learning process.
#     """
#     def __init__(self, messages: List[dict]):
#         self.messages = messages if messages is not None else []
    
#     def update_rollout_messages(self, new_message: dict) -> List[dict]:
#         """Update the rollout messages with new messages."""
#         messages = self.messages
#         role = new_message['role']
#         content_list = new_message['content']
#         if isinstance(content_list, str):
#             content_list = [{"type": "text", "text": content_list}]
#         if isinstance(messages, np.ndarray):
#             messages = messages.tolist()
#         assert isinstance(content_list, list), f"content_list should be a list, but got {type(content_list)}"
        
#         if messages[-1]['role'] != role:
#             messages.append({'role': role, 'content': content_list})
#         else:
#             for content in content_list:
#                 if isinstance(content, dict) and content.get('type') == 'text' and messages[-1]['content'][-1].get('type') == 'text':
#                     messages[-1]['content'][-1]['text'] += content['text']
#                 else:
#                     messages[-1]['content'].append(content)
#         return messages

#     def tolist(self):
#         """Convert the messages to a list format."""
#         return self.messages.copy()
    
#     def __copy__(self):
#         """Create a shallow copy of the RolloutMessagesMixin instance."""
#         return RolloutMessagesMixin(nested_copy(self.messages))

class RolloutMessagesMixin:
    """Mixin class to handle rollout messages in reinforcement learning datasets.

    This mixin provides methods to update and manage rollout messages, which are used
    to store the conversation history and interactions during the reinforcement learning process.
    """
    def __init__(self, messages: List[dict]):
        # 修复: 处理字符串输入
        if messages is None:
            self.messages = []
        elif isinstance(messages, str):
            # 如果是 JSON 字符串,尝试解析
            import json
            try:
                parsed = json.loads(messages)
                self.messages = parsed if isinstance(parsed, list) else [parsed]
            except (json.JSONDecodeError, TypeError):
                # 如果解析失败,包装成列表
                self.messages = [{"role": "user", "content": [{"type": "text", "text": messages}]}]
        elif isinstance(messages, list):
            self.messages = messages
        else:
            # 其他类型,尝试转换
            self.messages = list(messages) if hasattr(messages, '__iter__') else [messages]
    
    def update_rollout_messages(self, new_message: dict) -> List[dict]:
        """Update the rollout messages with new messages."""
        # 确保 messages 是列表
        messages = self.messages
        if isinstance(messages, str):
            import json
            try:
                messages = json.loads(messages)
            except (json.JSONDecodeError, TypeError):
                messages = []
            self.messages = messages if isinstance(messages, list) else []
        
        role = new_message['role']
        content_list = new_message['content']
        if isinstance(content_list, str):
            content_list = [{"type": "text", "text": content_list}]
        if isinstance(messages, np.ndarray):
            messages = messages.tolist()
        assert isinstance(content_list, list), f"content_list should be a list, but got {type(content_list)}"
        
        if messages[-1]['role'] != role:
            messages.append({'role': role, 'content': content_list})
        else:
            for content in content_list:
                if isinstance(content, dict) and content.get('type') == 'text' and messages[-1]['content'][-1].get('type') == 'text':
                    messages[-1]['content'][-1]['text'] += content['text']
                else:
                    messages[-1]['content'].append(content)
        return messages

    def tolist(self):
        """Convert the messages to a list format."""
        # 修复: 处理字符串和其他类型
        if isinstance(self.messages, str):
            import json
            try:
                parsed = json.loads(self.messages)
                return parsed if isinstance(parsed, list) else [parsed]
            except (json.JSONDecodeError, TypeError):
                return [self.messages]
        elif isinstance(self.messages, list):
            return self.messages.copy()
        elif isinstance(self.messages, np.ndarray):
            return self.messages.tolist()
        elif hasattr(self.messages, 'tolist'):
            return self.messages.tolist()
        else:
            return list(self.messages) if hasattr(self.messages, '__iter__') else [self.messages]
    
    def __copy__(self):
        """Create a shallow copy of the RolloutMessagesMixin instance."""
        return RolloutMessagesMixin(nested_copy(self.messages))

class VerlToolRLHFDataset(RLHFDataset):
    """A dataset class for reinforcement learning tasks in verl-tool.

    This class extends the base RLHFDataset class to provide additional functionality
    specific to verl-tool, such as custom data loading and processing methods.
    """

    # 定义支持的 ground truth 字段（优先级从高到低）
    GROUND_TRUTH_FIELDS = [
        'ground_truth',
        'answer', 
        'label',
        'target',
        'reference',
    ]
    
    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """

        row_dict: dict = self.dataframe[item]
        start = time.time()
        rollout_messages = self._build_rollout_messages(row_dict)
        # print(f'finish getting {item}-th item rollout messages in {time.time() - start} seconds')
        start = time.time()
        result = super().__getitem__(item)
        # print(f"row_dict===========❓❓❓: {row_dict}")
        # print(f"result===========❓❓❓: {result}")
        result['rollout_messages'] = rollout_messages
        # print(f'finish getting {item}-th item in {time.time() - start} seconds')

        # print(f"row_dict===========❓❓❓: {row_dict}")

        if 'score' in row_dict:
            result['score'] = row_dict['score']
        else:
            result['score'] = 0.6
        
        # if isinstance(extra_info, dict) and 'score' in extra_info:
        #     result['score'] = extra_info['score']
        # else:
        #     result['score'] = 0.6
        
        # print(f"result['score']===========❓❓❓: {result['score']}")
        # check if result['score'] is a float
        # assert isinstance(result['score'], float), f"result['score'] should be a float, but got {type(result['score'])}"
        # ✅ 新增：包装 reward_model 结构
        result = self._wrap_reward_model_structure(result, row_dict)
        
        return result
    
    def maybe_filter_out_long_prompts(self, dataframe: datasets.Dataset = None):
        # filter out too long prompts
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            processor = self.processor
            image_key = self.image_key
            video_key = self.video_key

            if processor is not None:
                from verl.utils.dataset.vision_utils import process_image, process_video

                def doc2len(doc) -> int:
                    messages = self._build_messages(doc)
                    raw_prompt = self.processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False
                    )
                    images = (
                        [process_image(image) for image in doc[image_key]] if image_key in doc else None # changed to get images from doc
                    )
                    videos = (
                        [process_video(video) for video in doc[video_key]] if video_key in doc else None # changed to get videos from doc
                    )

                    return len(processor(text=[raw_prompt], images=images, videos=videos)["input_ids"][0])

            else:

                def doc2len(doc) -> int:
                    # 与 verl RLHFDataset 一致：problem/prompt 可能是纯字符串，不能直接传给 apply_chat_template
                    messages = self._build_messages(doc)
                    return len(tokenizer.apply_chat_template(messages, add_generation_prompt=True))

            dataframe = dataframe.filter(
                lambda doc: doc2len(doc) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )

            print(f"filter dataset len: {len(dataframe)}")
        return dataframe
    
    # def _build_rollout_messages(self, example: dict):
    #     print(f"example[self.prompt_key]===========❓❓❓: {example[self.prompt_key]}")
    #     messages = deepcopy(example[self.prompt_key])

    #     if self.image_key in example or self.video_key in example:
    #         for message in messages:
    #             content = message["content"]
    #             content_list = []
    #             try:
    #                 segments = re.split("(<image>|<video>)", content)
    #             except Exception as e:
    #                 raise ValueError(f"Error splitting content: {content}") from e
    #             segments = [item for item in segments if item != ""]
    #             segment_idx = defaultdict(int)
    #             for segment in segments:
    #                 if segment == "<image>":
    #                     content_list.append({"type": "image", "image": example[self.image_key][segment_idx[segment]]["image"]})
    #                     segment_idx[segment] += 1
    #                 elif segment == "<video>":
    #                     content_list.append({"type": "video", "video": example[self.video_key][segment_idx[segment]]["video"]})
    #                     segment_idx[segment] += 1
    #                 else:
    #                     content_list.append({"type": "text", "text": segment})

    #             message["content"] = content_list

    #     if self.processor is not None:
    #         # multi-modal inputs
    #         from verl_tool.llm_agent.vision_utils import encode_image_url, encode_video_url
    #         for i, message in enumerate(messages):
    #             if isinstance(message['content'], list):
    #                 for j in range(len(message['content'])):
    #                     content = message['content'][j]
    #                     if content['type'] == 'image':
    #                         message['content'][j] = {
    #                             "type": "image_url",
    #                             "image_url": {
    #                                 "url": encode_image_url(content['image']),
    #                             }
    #                         }
    #                         assert Path(content['image']).exists(), f"Image file {content['image']} does not exist."
    #                     elif content['type'] == 'video':
    #                         message['content'][j] = {
    #                             "type": "video_url",
    #                             "video_url": {
    #                                 "url": encode_video_url(content['video']),
    #                             }
    #                         }
    #                         assert Path(content['video']).exists(), f"Video file {content['video']} does not exist."
    #                     elif content['type'] == 'text':
    #                         message['content'][j] = {
    #                             "type": "text",
    #                             "text": content['text']
    #                         }
    #                     else:
    #                         raise ValueError(f"Unknown content element type: {content['type']}")
    #             elif isinstance(message['content'], str):
    #                 message['content'] = [{"type": "text", "text": message['content']}]
    #             else:
    #                 raise ValueError(f"Unknown content type: {type(message['content'])}")
                    
    #     return RolloutMessagesMixin(messages)

    def _build_rollout_messages(self, example: dict):
        prompt_data = example[self.prompt_key]
        
        # ✅ 添加字符串处理逻辑
        if isinstance(prompt_data, str):
            # 将字符串转换为标准消息格式
            messages = [{
                "role": "user",
                "content": prompt_data
            }]
        elif isinstance(prompt_data, list):
            messages = deepcopy(prompt_data)
        else:
            raise ValueError(f"Unsupported prompt type: {type(prompt_data)}")

        if self.image_key in example or self.video_key in example:
            for message in messages:
                content = message["content"]
                
                # ✅ 确保 content 是字符串
                if not isinstance(content, str):
                    continue
                    
                content_list = []
                try:
                    segments = re.split("(<image>|<video>)", content)
                except Exception as e:
                    raise ValueError(f"Error splitting content: {content}") from e
                segments = [item for item in segments if item != ""]
                segment_idx = defaultdict(int)
                for segment in segments:
                    if segment == "<image>":
                        content_list.append({"type": "image", "image": example[self.image_key][segment_idx[segment]]["image"]})
                        segment_idx[segment] += 1
                    elif segment == "<video>":
                        content_list.append({"type": "video", "video": example[self.video_key][segment_idx[segment]]["video"]})
                        segment_idx[segment] += 1
                    else:
                        content_list.append({"type": "text", "text": segment})

                message["content"] = content_list

        if self.processor is not None:
            # multi-modal inputs
            from verl_tool.llm_agent.vision_utils import encode_image_url, encode_video_url
            for i, message in enumerate(messages):
                if isinstance(message['content'], list):
                    for j in range(len(message['content'])):
                        content = message['content'][j]
                        if content['type'] == 'image':
                            message['content'][j] = {
                                "type": "image_url",
                                "image_url": {
                                    "url": encode_image_url(content['image']),
                                }
                            }
                            assert Path(content['image']).exists(), f"Image file {content['image']} does not exist."
                        elif content['type'] == 'video':
                            message['content'][j] = {
                                "type": "video_url",
                                "video_url": {
                                    "url": encode_video_url(content['video']),
                                }
                            }
                            assert Path(content['video']).exists(), f"Video file {content['video']} does not exist."
                        elif content['type'] == 'text':
                            message['content'][j] = {
                                "type": "text",
                                "text": content['text']
                            }
                        else:
                            raise ValueError(f"Unknown content element type: {content['type']}")
                elif isinstance(message['content'], str):
                    message['content'] = [{"type": "text", "text": message['content']}]
                else:
                    raise ValueError(f"Unknown content type: {type(message['content'])}")

        # print('messages===========❓❓❓: ', messages)         
        return RolloutMessagesMixin(messages)

    def _extract_ground_truth(self, row_dict: dict) -> any:
        """从原始数据中提取 ground truth
        
        Args:
            row_dict: 原始数据行
            
        Returns:
            ground truth 值，如果找不到返回 None
        """
        # 按优先级查找 ground truth
        for field in self.GROUND_TRUTH_FIELDS:
            if field in row_dict and row_dict[field] is not None:
                return row_dict[field]
        
        # 检查 extra_info 中是否有 ground truth
        extra_info = row_dict.get('extra_info', {})
        if isinstance(extra_info, dict):
            for field in self.GROUND_TRUTH_FIELDS:
                if field in extra_info and extra_info[field] is not None:
                    return extra_info[field]
        
        return None

    def _wrap_reward_model_structure(self, result: dict, row_dict: dict) -> dict:
        """将数据包装成 reward_model 需要的格式
        
        Args:
            result: 处理后的结果字典
            row_dict: 原始数据行
            
        Returns:
            包装后的结果字典
        """
        # 如果已经有 reward_model 结构，直接返回
        if 'reward_model' in result:
            return result
        
        # 提取 ground truth
        ground_truth = self._extract_ground_truth(row_dict)
        
        if ground_truth is None:
            # 打印警告信息（只打印一次）
            if not hasattr(self, '_warned_missing_gt'):
                available_keys = list(row_dict.keys())
                print(f"⚠️ Warning: Cannot find ground truth in data.")
                print(f"   Available keys: {available_keys}")
                print(f"   Supported fields: {self.GROUND_TRUTH_FIELDS}")
                print(f"   Will use empty ground_truth for reward calculation.")
                self._warned_missing_gt = True
            
            # 使用空字符串作为默认值
            ground_truth = ""
        
        # 创建 reward_model 结构
        result['reward_model'] = {
            'ground_truth': ground_truth
        }
        
        return result