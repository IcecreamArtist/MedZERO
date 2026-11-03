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

"""
Ray-based test runner for loading checkpoints and running evaluation.
"""

import torch
from pathlib import Path
from typing import Dict, Any
from torch.utils.data import DataLoader

from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
from verl.utils.tracking import Tracking
from verl.protocol import DataProto


class RayTestRunner:
    """Test runner for evaluating trained models."""
    
    def __init__(
        self,
        config,
        tokenizer,
        processor,
        role_worker_mapping,
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls,
        reward_fn,
        test_dataset,
        collate_fn,
        checkpoint_path: str,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.ray_worker_group_cls = ray_worker_group_cls
        self.reward_fn = reward_fn
        self.test_dataset = test_dataset
        self.collate_fn = collate_fn
        self.checkpoint_path = checkpoint_path
        
        # Setup logger
        self.logger = Tracking(
            project_name=config.trainer.get("project_name", "test_only"),
            experiment_name=config.trainer.get("experiment_name", "test"),
            default_backend=config.trainer.get("logger", ["console"]),
        )
        
        self.actor_rollout_wg = None
        
    def init_workers(self):
        """Initialize the actor rollout worker group."""
        print("\n" + "=" * 80)
        print("Initializing workers...")
        print(f"resource_pool_manager type: {type(self.resource_pool_manager)}")
        print(f"resource_pool_dict: {self.resource_pool_manager.resource_pool_dict}")
        print(f"mapping: {self.resource_pool_manager.mapping}")
        print("=" * 80 + "\n")
        
        # ✅ Create actor rollout worker group
        try:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            print(f"✅ Got resource pool: {resource_pool}")
        except KeyError as e:
            print(f"❌ KeyError: {e}")
            print(f"Available keys: {list(self.resource_pool_manager.resource_pool_dict.keys())}")
            raise
        
        self.actor_rollout_wg = self.ray_worker_group_cls(
            resource_pool=resource_pool,
            ray_cls_with_init=self.role_worker_mapping[Role.ActorRollout],
            name=Role.ActorRollout,
        )
        
        # ✅ Initialize model (参考 ray_trainer.py 的初始化方式)
        from omegaconf import OmegaConf
        
        # 使用完整的 actor_rollout_ref 配置
        actor_config = self.config.actor_rollout_ref
        
        # 覆盖模型路径为 checkpoint 路径
        actor_config_copy = OmegaConf.to_container(actor_config, resolve=True)
        actor_config_copy = OmegaConf.create(actor_config_copy)
        actor_config_copy.model.path = self.checkpoint_path
        
        print(f"Initializing actor with config:")
        print(f"  model.path: {actor_config_copy.model.path}")
        print(f"  rollout: {actor_config_copy.rollout}")
        
        # ✅ 调用 init_model（这个方法在 RayWorkerGroup 中存在）
        self.actor_rollout_wg.init_model(actor_config_copy)
        
        print("Workers initialized successfully!")
        
    def test(self) -> Dict[str, Any]:
        """Run test evaluation."""
        print("\nStarting test evaluation...")
        
        # Create test dataloader
        test_dataloader = DataLoader(
            dataset=self.test_dataset,
            batch_size=self.config.data.test_batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=self.collate_fn,
        )
        
        all_metrics = []
        total_samples = 0
        
        # Iterate through test batches
        for batch_idx, batch_dict in enumerate(test_dataloader):
            print(f"\nProcessing batch {batch_idx + 1}/{len(test_dataloader)}...")
            
            # ✅ Convert to DataProto
            batch = DataProto.from_single_dict(batch_dict)
            
            # ✅ Prepare generation batch
            gen_batch = batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids"],
            )
            
            gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "do_sample": self.config.rollout.get("do_sample", True),
                "validate": True,
            }
            
            # ✅ Generate responses
            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
            
            # ✅ Union with original batch
            batch = batch.union(gen_batch_output)
            
            # ✅ Compute rewards
            from verl_tool.trainer.ppo.reward import compute_reward
            reward_tensor, reward_extra_infos = compute_reward(batch, self.reward_fn)
            
            # ✅ Compute metrics
            batch_metrics = self.compute_metrics(batch, reward_tensor, reward_extra_infos)
            all_metrics.append(batch_metrics)
            
            total_samples += len(batch.batch["input_ids"])
            
            # Log progress
            print(f"Processed {total_samples}/{len(self.test_dataset)} samples")
            print(f"Batch metrics: {batch_metrics}")
        
        # Aggregate metrics
        final_metrics = self.aggregate_metrics(all_metrics)
        
        # Log final results
        self.logger.log(final_metrics, step=0)
        
        print("\nTest evaluation completed!")
        return final_metrics
    
    def compute_metrics(self, batch, reward_tensor, reward_extra_infos) -> Dict[str, float]:
        """Compute metrics for a batch."""
        metrics = {}
        
        # ✅ Extract rewards from tensor
        if reward_tensor is not None:
            rewards = reward_tensor.sum(dim=-1).cpu().numpy()  # Sum over sequence length
            metrics["mean_reward"] = float(rewards.mean())
            metrics["max_reward"] = float(rewards.max())
            metrics["min_reward"] = float(rewards.min())
            metrics["std_reward"] = float(rewards.std())
        
        # ✅ Compute response lengths
        if "responses" in batch.batch:
            responses = batch.batch["responses"]
            lengths = responses.size(1)
            metrics["mean_response_length"] = float(lengths)
        
        # ✅ Add reward extra info
        if reward_extra_infos:
            for key, values in reward_extra_infos.items():
                if values:
                    import numpy as np
                    mean_value = np.mean([v for v in values if v is not None])
                    metrics[f"reward_extra_info/{key}"] = float(mean_value)
        
        return metrics
    
    def aggregate_metrics(self, all_metrics) -> Dict[str, float]:
        """Aggregate metrics across all batches."""
        if not all_metrics:
            return {}
        
        aggregated = {}
        keys = all_metrics[0].keys()
        
        for key in keys:
            values = [m[key] for m in all_metrics if key in m]
            if values:
                aggregated[f"test/{key}"] = sum(values) / len(values)
        
        aggregated["test/num_batches"] = len(all_metrics)
        aggregated["test/total_samples"] = len(self.test_dataset)
        
        return aggregated


if __name__ == "__main__":
    print("This module should be imported, not run directly.")
    print("Use: python -m verl_tool.trainer.test_only")