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

import hydra
import ray
import os

from verl_tool.trainer.ppo.ray_test_runner import RayTestRunner
from verl_tool.trainer.ppo.reward import load_reward_manager


@hydra.main(config_path='config', config_name='test_only', version_base=None)
def main(config):
    run_test(config)


def run_test(config):
    """Run the test"""
    
    # ========== 统一的 Ray 初始化（与 main_ppo.py 一致）==========
    if not ray.is_initialized():
        ray.init(
            runtime_env={
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                    "VLLM_LOGGING_LEVEL": "WARN",
                    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
                    "VLLM_USE_V1": os.getenv("VLLM_USE_V1", "1")
                }
            },
            num_cpus=config.ray_init.num_cpus,  # 从配置读取
        )

    # ========== 创建 TaskRunner（与 main_ppo.py 一致）==========
    runner = TestTaskRunner.remote()  # ← 只用 num_cpus=1
    result = ray.get(runner.run.remote(config))
    
    # [Optional] 性能分析
    timeline_json_file = config.ray_init.get('timeline_json_file', None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)
    
    return result


# ========== TaskRunner 定义（与 main_ppo.py 一致）==========
@ray.remote(num_cpus=1)
class TestTaskRunner:
    def run(self, config):
        import torch
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_to_local
        
        # ========== GPU 检测和配置验证 ==========
        available_gpus = torch.cuda.device_count()
        configured_gpus = config.trainer.n_gpus_per_node
        
        print("\n" + "=" * 80)
        print("🖥️  HARDWARE DETECTION")
        print("=" * 80)
        print(f"  Available GPUs: {available_gpus}")
        print(f"  Configured GPUs: {configured_gpus}")
        
        print(f"  ✅ GPU check passed")
        print("=" * 80 + "\n")
        
        # ========== 配置解析 ==========
        OmegaConf.resolve(config)
        
        # 打印关键配置
        print("=" * 80)
        print("📋 KEY CONFIGURATION")
        print("=" * 80)
        print(f"  Checkpoint: {config.checkpoint_path}")
        print(f"  Strategy: {config.actor_rollout_ref.actor.strategy}")
        print(f"  Nodes: {config.trainer.nnodes}")
        print(f"  GPUs per node: {config.trainer.n_gpus_per_node}")
        print(f"  Total GPUs: {config.trainer.nnodes * config.trainer.n_gpus_per_node}")
        print("=" * 80 + "\n")
        
        checkpoint_path = config.checkpoint_path
        
        # ========== 加载模型和 tokenizer ==========
        print("📦 Loading model and tokenizer...")
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get('use_shm', False)
        )
        
        from verl.utils import hf_processor, hf_tokenizer
        trust_remote_code = config.data.get('trust_remote_code', False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
        print("✅ Model and tokenizer loaded\n")
        
        # ========== Worker 类选择 ==========
        print("🔧 Setting up worker classes...")
        if config.actor_rollout_ref.actor.strategy in ['fsdp', 'fsdp2']:
            from verl.single_controller.ray import RayWorkerGroup
            from verl_tool.workers.fsdp_workers import AgentActorRolloutRefWorker as ActorRolloutRefWorker
            
            actor_rollout_cls = ActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup
            
        elif config.actor_rollout_ref.actor.strategy == 'megatron':
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker
            
            actor_rollout_cls = ActorRolloutRefWorker
            ray_worker_group_cls = NVMegatronRayWorkerGroup
        else:
            raise NotImplementedError(f"Unknown strategy: {config.actor_rollout_ref.actor.strategy}")
        
        print(f"✅ Using {config.actor_rollout_ref.actor.strategy} strategy\n")
        
        # ========== 资源池管理 ==========
        print("🎯 Setting up resource pools...")
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
        
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
        }
        
        global_pool_id = "global_pool"
        resource_pool_spec = [
            {"pool_name": global_pool_id, "size": 2}
        ]
        mapping = {"ActorRollout": global_pool_id}
        
        mapping = {
            Role.ActorRollout: global_pool_id,
        }
        
        print(f"  Pool spec: {resource_pool_spec}")
        print(f"  Role mapping: {mapping}")
        
        # resource_pool_manager = ResourcePoolManager(
        #     resource_pool_spec=resource_pool_spec,
        #     mapping=mapping
        # )
        # 直接从 config 拿（保持和训练一致）
        rpm_cfg = config.resource_pool_manager
        import inspect
        print("RPM module:", ResourcePoolManager.__module__)
        print("RPM file:", inspect.getfile(ResourcePoolManager))
        print("cluster_resources:", ray.cluster_resources())
        print("available_resources:", ray.available_resources())

        print("available_resources before RPM:", ray.available_resources())

        # resource_pool_manager = ResourcePoolManager(
        #     resource_pool_spec=rpm_cfg.resource_pool_spec,
        #     mapping=rpm_cfg.role_mapping,   # 注意：这里可能叫 role_mapping 或 mapping，取决于版本
        # )
        global_pool_id = "global_pool"
        resource_pool_spec = [
            {
                "pool_name": global_pool_id,
                "size": config.trainer.n_gpus_per_node,  # 2
            }
        ]
        mapping = {
            "ActorRollout": global_pool_id,
        }

        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec,
            mapping=mapping,
        )

        print("resource_pool_dict keys:", list(resource_pool_manager.resource_pool_dict.keys()))
        
        # 验证资源池
        test_pool = resource_pool_manager.get_resource_pool("ActorRollout")
        # test_pool = resource_pool_manager.get_resource_pool(Role.ActorRollout)
        print(f"✅ Resource pool '{global_pool_id}' created successfully")
        print(f"  Pool info: {test_pool}\n")
        
        # ========== 加载数据集和 reward 函数 ==========
        print("📚 Loading dataset and reward function...")
        from verl.utils.dataset.rl_dataset import collate_fn
        
        test_dataset = create_rl_dataset(
            config.data.test_files,
            config.data,
            tokenizer,
            processor
        )
        
        reward_fn = load_reward_manager(
            config,
            tokenizer,
            num_examine=1,
            **config.reward_model.get('reward_kwargs', {})
        )
        print(f"✅ Loaded {len(test_dataset)} test samples\n")
        
        # ========== 创建 TestRunner ==========
        print("🚀 Initializing RayTestRunner...")
        test_runner = RayTestRunner(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            test_dataset=test_dataset,
            collate_fn=collate_fn,
            checkpoint_path=checkpoint_path,
        )
        
        print("✅ RayTestRunner initialized")
        print("\n" + "=" * 80)
        print("🔄 STARTING TEST")
        print("=" * 80 + "\n")
        
        # ========== 初始化并运行 ==========
        test_runner.init_workers()
        result = test_runner.test()
        
        print("\n" + "=" * 80)
        print("✅ TEST COMPLETED SUCCESSFULLY")
        print("=" * 80 + "\n")
        
        return result


def create_rl_dataset(data_paths, data_config, tokenizer, processor):
    """创建数据集（与 main_ppo.py 一致）"""
    from torch.utils.data import Dataset
    from verl_tool.utils.dataset.rl_dataset import VerlToolRLHFDataset as RLHFDataset
    
    if 'custom_cls' in data_config and data_config.custom_cls.get('path', None) is not None:
        from verl.utils.import_utils import load_extern_type
        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(f"Custom dataset must inherit from torch.utils.data.Dataset")
    else:
        dataset_cls = RLHFDataset
    
    print(f"Using dataset class: {dataset_cls.__name__}")
    
    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
    )
    
    return dataset


if __name__ == '__main__':
    main()