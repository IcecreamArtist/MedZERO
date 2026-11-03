# test_dataset_loading.py
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from datasets import load_dataset
from transformers import AutoTokenizer
from verl.utils.dataset import RLHFDataset

print("=" * 60)
print("1. 直接从 HuggingFace Hub 加载数据集")
print("=" * 60)

# 直接加载，不经过 RLHFDataset
dataset = load_dataset("hiyouga/math12k", split="train")
print(f"✅ 训练集大小: {len(dataset)}")
print(f"✅ 列名: {dataset.column_names}")
print(f"\n前 3 行:")
for i in range(min(3, len(dataset))):
    print(f"\nSample {i}:")
    print(dataset[i])

print("\n" + "=" * 60)
print("2. 加载 Tokenizer")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-4B-Base",
    trust_remote_code=True
)
print(f"✅ Tokenizer 加载成功")

print("\n" + "=" * 60)
print("3. 测试通过 RLHFDataset 加载（禁用过滤）")
print("=" * 60)

try:
    rlhf_dataset = RLHFDataset(
        data_path="hiyouga/math12k@train",
        tokenizer=tokenizer,
        processor=None,
        prompt_key="problem",
        answer_key="answer",
        image_key="images",
        max_prompt_length=2048,
        truncation="right",
        format_prompt=None,  # 先不用模板
        min_pixels=65536,
        max_pixels=262144,
        filter_overlong_prompts=False,  # 禁用过滤
    )
    
    print(f"✅ RLHFDataset 大小: {len(rlhf_dataset)}")
    
    if len(rlhf_dataset) > 0:
        print(f"\n第一个样本:")
        sample = rlhf_dataset[0]
        for key, value in sample.items():
            if hasattr(value, 'shape'):
                print(f"  {key}: shape={value.shape}")
            else:
                print(f"  {key}: {type(value)}")
    
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("4. 测试通过 RLHFDataset 加载（启用过滤）")
print("=" * 60)

try:
    rlhf_dataset_filtered = RLHFDataset(
        data_path="hiyouga/math12k@train",
        tokenizer=tokenizer,
        processor=None,
        prompt_key="problem",
        answer_key="answer",
        image_key="images",
        max_prompt_length=128,  # 使用配置中的小值
        truncation="right",
        format_prompt='./examples/format_prompt/math_format.jinja',
        min_pixels=65536,
        max_pixels=262144,
        filter_overlong_prompts=True,  # 启用过滤
    )
    
    print(f"✅ 过滤后 RLHFDataset 大小: {len(rlhf_dataset_filtered)}")
    
    if len(rlhf_dataset_filtered) == 0:
        print("⚠️  所有数据都被过滤掉了！")
        print("💡 建议增大 max_prompt_length 或禁用 filter_overlong_prompts")
    
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("5. 分析提示词长度分布")
print("=" * 60)

if len(dataset) > 0 and "problem" in dataset.column_names:
    lengths = []
    for i in range(min(1000, len(dataset))):  # 只分析前 1000 个
        text = dataset[i]["problem"]
        encoded = tokenizer.encode(text, add_special_tokens=False)
        lengths.append(len(encoded))
    
    lengths.sort()
    print(f"最小长度: {lengths[0]}")
    print(f"最大长度: {lengths[-1]}")
    print(f"平均长度: {sum(lengths)/len(lengths):.2f}")
    print(f"中位数: {lengths[len(lengths)//2]}")
    
    for threshold in [128, 256, 512, 1024, 2048]:
        count = sum(1 for l in lengths if l <= threshold)
        print(f"长度 <= {threshold}: {count}/{len(lengths)} ({count/len(lengths)*100:.1f}%)")