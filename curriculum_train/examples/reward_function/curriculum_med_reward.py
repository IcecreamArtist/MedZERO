"""
Medical curriculum reward function.

除了在 compute_score 中解析答案方式不同（适配 medical question 的 \boxed{X}，X 为 A–J），
其余逻辑整体与 curriculum_reward.py 保持一致：
- 调用同一个 vLLM executor server（端口 5000/5001）
- 使用相同的 cluster penalty 与 tool reward 设计
"""

import os
import json
import random
from typing import Dict, List

import regex as re
from mathruler.grader import extract_boxed_content, grade_answer  # 保持与 curriculum_reward.py 一致的依赖
import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.cluster import AgglomerativeClustering
import numpy as np

# Triplet helpers for curriculum KG stage-C:
# - parse_triplets_from_text: parse <triplets>...</triplets> or CSV/arrow lines
# - append_triplets_csv: append generated triplets to a separate CSV under storage,
#   WITHOUT overwriting the original KG file.
from verl.utils.kg_complete_dataset import (
    Triplet,
    append_triplets_csv,
    parse_triplets_from_text,
)


STORAGE_PATH = os.getenv("STORAGE_PATH", "")

# 避免本地 vLLM 服务走代理（与 curriculum_reward.py 一致）
os.environ["NO_PROXY"] = "0.0.0.0,127.0.0.1"



def _get_server_ports() -> List[int]:
    """
    Resolve reward server ports from environment.
    Priority:
      1) VLLM_SERVERS="5002,5003"
      2) VLLM_BASE_PORT=5000 -> [5000, 5001]
      3) fallback [5000, 5001]
    """
    servers = (os.getenv("VLLM_SERVERS") or "").strip()
    if servers:
        ports: List[int] = []
        for part in servers.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                ports.append(int(part))
            except ValueError:
                continue
        if ports:
            return ports

    base_port_raw = (os.getenv("VLLM_BASE_PORT") or "").strip()
    if base_port_raw:
        try:
            base_port = int(base_port_raw)
            return [base_port, base_port + 1]
        except ValueError:
            pass

    return [5000, 5001]

def _bleu_distance_matrix(sentences):
    """
    NOTE:
    Do not use process-based parallelism (e.g. joblib loky) here.
    This function runs inside Ray reward workers, and spawning child
    processes can fail with module deserialization errors such as
    `ModuleNotFoundError: custom_reward_fn`.
    """
    n = len(sentences)
    dist = np.zeros((n, n))
    smoother = SmoothingFunction().method1
    for i in range(n):
        for j in range(i + 1, n):
            ref = [sentences[j].split()]
            hyp = sentences[i].split()
            score = sentence_bleu(ref, hyp, smoothing_function=smoother)
            dist[i, j] = dist[j, i] = 1 - score

    return dist

# def _bleu_distance_matrix(sentences):
#     n = len(sentences)
#     dist = np.zeros((n, n))
#     smoother = SmoothingFunction().method1
#     for i in tqdm(range(n), desc="  - Calculating BLEU distance matrix", leave=False):
#         for j in range(i, n):
#             if i == j:
#                 score = 1.0
#             else:
#                 ref = [sentences[j].split()]
#                 hyp = sentences[i].split()
#                 score = sentence_bleu(ref, hyp, smoothing_function=smoother)
#             dist[i, j] = dist[j, i] = 1 - score
#     return dist


def cluster_share_per_problem(
    problems,
    distance_threshold: float = 0.5,
    linkage: str = "average",
):
    if not problems:
        return []
    print("start clustering")
    start_time = time.time()
    dist_mat = _bleu_distance_matrix(problems)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="precomputed",
        linkage=linkage,
    )
    labels = clustering.fit_predict(dist_mat)
    print(f"end clustering, time: {time.time() - start_time}")
    total = len(problems)
    cluster_size = Counter(labels)
    cluster_ratio = {lab: sz / total for lab, sz in cluster_size.items()}

    proportions = [cluster_ratio[lab] for lab in labels]
    return proportions


def generate_temp_filename(prefix: str = "temp_med", suffix: str = ".json") -> str:
    """
    生成临时文件名，保存到 STORAGE_PATH/temp_results 目录。
    与 curriculum_reward.py 的 generate_temp_filename 逻辑一致（基于时间戳和随机数）。
    """
    timestamp = int(time.time() * 1000)
    rand_part = random.randint(0, 99999)
    return f"{STORAGE_PATH}/temp_results/{prefix}_{timestamp}_{rand_part}{suffix}"


def split_list(lst, n: int = 2):
    """
    将列表平均切分为 n 份（尽量均匀），用于分发到多个 vLLM server。
    实现与 curriculum_reward.py 保持一致。
    """
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n)]


def fetch(index: int, path: str, ports: List[int]) -> bool:
    """
    调用与 curriculum_reward.py 相同的 vLLM executor 服务：
    - 端口为 5000 + index（即 5000 / 5001）
    - 发送 ?name=<temp_json_path> 到 /hello
    """
    read_t = float(os.environ.get("AGENT0_CURRICULUM_TOOL_HTTP_TIMEOUT", "7200"))
    conn_t = float(os.environ.get("AGENT0_CURRICULUM_TOOL_CONNECT_TIMEOUT", "30"))
    response = requests.get(
        f"http://0.0.0.0:{ports[index]}/hello",
        params={"name": path},
        timeout=(conn_t, read_t),
    )
    response.raise_for_status()
    return True


def generate_results(data: List[Dict[str, str]]):
    """
    将 {question, answer} 列表分片，发送到若干 vLLM executor server（/hello），
    每个 server 负责一个端口（5000 + index），返回 *_results.json。
    逻辑与 curriculum_reward.py 的 generate_results 完全一致。
    """
    if not data:
        return []

    ports = _get_server_ports()
    num_servers = len(ports)
    if num_servers <= 0:
        ports = [5000, 5001]
        num_servers = 2

    datas = split_list(data, num_servers)
    random_names = [
        generate_temp_filename(prefix=f"temp_med_{i}", suffix=".json")
        for i in range(num_servers)
    ]
    os.makedirs(f"{STORAGE_PATH}/temp_results", exist_ok=True)

    for i in range(num_servers):
        with open(random_names[i], "w") as f:
            json.dump(datas[i], f, indent=4)

    t0 = time.time()

    final_results = []
    with ThreadPoolExecutor(max_workers=num_servers) as executor:
        futures = [executor.submit(fetch, i, random_names[i], ports) for i in range(num_servers)]

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="  - Servers processing"
        ):
            future.result()  # Simplified to just get the result

    print(f"[TIMER]   generate_results -> server fetch: {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()

    for i in tqdm(range(num_servers), desc="  - Reading result files", leave=False):
        result_path = random_names[i].replace(".json", "_results.json")
        if os.path.exists(result_path):
            with open(result_path, "r") as f:
                final_results.extend(json.load(f))
            os.remove(result_path)

    print(f"[TIMER]   generate_results -> read result files: {time.time() - t0:.1f}s", flush=True)


    return final_results


# 下面两个函数保持与 curriculum_reward.py 一致，目前在本 pipeline 中不会被调用，
# 但保留以便将来可能复用。
def format_reward(predict: str) -> float:
    pattern = re.compile(r"<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
    format_match = re.fullmatch(pattern, predict)
    return 1.0 if format_match else 0.0


def accuracy_reward(predict: str, ground_truth: str) -> float:
    answer = extract_boxed_content(predict)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0


def calculate_tool_reward(predict: str, weight: float = 0.05, cap: int = 4) -> float:
    if not predict:
        return 0.0

    tool_call_count = len(re.findall(r"```output", predict))

    capped_calls = min(tool_call_count, cap)

    return capped_calls * weight


def _extract_med_answer_letter(predict: str) -> str:
    """
    从 medical curriculum agent 的输出中提取答案选项字母（A–J）。

    根据 RLHFDataset 中 questioner_med_format 的约定：
    - 输出格式为：
        <question>
        {Full clinical vignette text + options (A)-(J)}
        </question>
        \\boxed{X}
      其中 X 为 A–J。
    """
    num_options = int(os.getenv("MED_NUM_OPTIONS", "10"))
    if not 2 <= num_options <= 10:
        return ""
    valid_letters = "".join(chr(ord("A") + i) for i in range(num_options))
    # 先尝试匹配显式的 \boxed{X}
    matches = re.findall(rf"\\boxed\{{([{valid_letters}])\}}", predict)
    if matches:
        return matches[-1].strip()

    # 兜底：从整个文本中找最后一个合法选项字母
    m = re.search(rf"([{valid_letters}])(?=[^A-Z]*$)", predict)
    return m.group(1).strip() if m else ""


def compute_score(
    predicts: List[str],
    ground_truths: List[str],
    format_weight: float = 0.1,
    file_path: str = "",
) -> List[Dict[str, float]]:
    """
    Medical curriculum reward:
    - 从 curriculum agent 的输出中解析 <question>...</question> 与 \\boxed{X}（X 为 A–J）。
    - 构造 {question, answer=X}，发送给 vLLM executor server（端口 5000/5001）评估得分（0/1）。
    - 使用与 curriculum_reward.py 相同的：
        * vLLM 返回 score 的形状（难度/不确定度）
        * cluster penalty（问题多样性约束）
        * tool reward（鼓励合理地使用工具）
    - 三元组写入：在算出每条 overall 之后，仅当 overall >= MED_CURRICULUM_TRIPLET_MIN_OVERALL
      才把该条 triplet **追加**到 `KG_GENERATED_DIR` 下**同一** curriculum_tmp CSV（整次 curriculum 一个文件；
      **与** data curation 阶段写在 `generated_triplets.csv` 的三元组**不是同一来源**，后者才供 executor KG_EXTRA）。
    """
    results: List[Dict[str, str]] = []

    # 可选：保留一份用于调试的预测样本
    # 如果调用方未显式传入 file_path，则自动构造一个基于 STORAGE_PATH/RUN_ID 的默认路径。
    if not file_path:
        try:
            log_dir = os.path.join(STORAGE_PATH or ".", "logs")
            os.makedirs(log_dir, exist_ok=True)
            run_id = os.getenv("RUN_ID", str(int(time.time() * 1000)))
            file_path = os.path.join(log_dir, f"curriculum_med_predicts_{run_id}.json")
        except Exception:
            file_path = ""

    if file_path:
        try:
            # 只保存前若干条以防文件过大
            sample_predicts = predicts[:200]
            with open(file_path, "w") as f:
                json.dump(sample_predicts, f, indent=2, ensure_ascii=False)
            print(f"[curriculum_med_reward] Saved sample predicts to: {file_path}", flush=True)
        except Exception as e:
            print(f"[curriculum_med_reward] Failed to save predicts to {file_path}: {e}", flush=True)

    # 与每条样本对齐的 triplet 列表（写入时机在算出 overall 之后，且可按门槛过滤）
    triplets_per_sample: List[List[Triplet]] = []

    t0 = time.time()

    for i in tqdm(range(len(predicts)), desc=" - Parsing medical predictions"):
        pred = predicts[i]
        questions = re.findall(r"<question>(.*?)</question>", pred, re.DOTALL)
        answer_letter = _extract_med_answer_letter(pred)

        # 1) 解析 question/answer，用于 executor 评分
        if questions and answer_letter:
            try:
                question = questions[-1].strip()
                answer = answer_letter.strip()
                results.append({"question": question, "answer": answer})
            except Exception:
                results.append({"question": "", "answer": ""})
        else:
            results.append({"question": "", "answer": ""})

        # 2) 解析 triplets（按样本索引保存，供 reward 门槛过滤后写入）
        trs: List[Triplet] = []
        try:
            trs = parse_triplets_from_text(pred) or []
        except Exception:
            trs = []
        triplets_per_sample.append(trs)

    print(f"[TIMER] Parsing predictions: {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    # 调用 vLLM executor server 评估 {question, answer}
    final_results = generate_results(results)
    print(f"[TIMER] generate_results: {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    # cluster penalty 与 tool_reward 逻辑与 curriculum_reward.py 一致
    penalty = cluster_share_per_problem(
        [result["question"] for result in final_results], distance_threshold=0.5
    )
    assert len(penalty) == len(final_results)
    print(f"[TIMER] cluster_share_per_problem: {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    scores: List[Dict[str, float]] = []
    for i in tqdm(range(len(final_results)), desc=" - Calculating final scores"):
        if final_results[i]["question"]:
            # 与 curriculum_reward 相同的 min(score, 1-score) 形状约束难度
            base_score = min(
                final_results[i]["score"], 1 - final_results[i]["score"]
            )
        else:
            base_score = -1

        final_score = (
            base_score
            - penalty[i]
            + calculate_tool_reward(predicts[i])
        )

        scores.append(
            {
                "overall": final_score,
                "format": 1 if final_results[i]["question"] else 0,
                "accuracy": penalty[i],
                "tool_reward": calculate_tool_reward(predicts[i]),
            }
        )
    print(f"[TIMER] calculate_final_scores: {time.time() - t0:.1f}s", flush=True)

    # 4) 将 triplet 追加到 curriculum_tmp/generated_triplets.csv（整次 curriculum 一个文件；与 data-curation 的 executor extra 分离）
    #    仅当该样本 overall >= MED_CURRICULUM_TRIPLET_MIN_OVERALL（未设 / none / off 则 -inf，等价于不按门槛过滤）
    t0 = time.time()
    _append = (os.getenv("MED_CURRICULUM_APPEND_TRIPLETS", "1") or "1").strip().lower()
    if _append not in ("0", "false", "no", "off"):
        min_raw = (os.getenv("MED_CURRICULUM_TRIPLET_MIN_OVERALL", "") or "").strip()
        if min_raw == "" or min_raw.lower() in ("none", "off"):
            min_overall = float("-inf")
        else:
            min_overall = float(min_raw)

        kept: List[Triplet] = []
        n_scores = len(scores)
        for i in range(len(predicts)):
            if i >= n_scores:
                break
            if scores[i]["overall"] < min_overall:
                continue
            kept.extend(triplets_per_sample[i])

        if kept:
            try:
                extra_cols = {
                    "source": "curriculum_med",
                    "run_id": os.getenv("RUN_ID", ""),
                }
                append_triplets_csv(kept, extra_cols=extra_cols)
            except Exception:
                print(
                    "[curriculum_med_reward] Failed to append generated triplets.",
                    flush=True,
                )
        else:
            print(
                "[curriculum_med_reward] No triplets passed reward gate (or none parsed).",
                flush=True,
            )
    else:
        print(
            "[curriculum_med_reward] MED_CURRICULUM_APPEND_TRIPLETS disabled; skipping append_triplets_csv.",
            flush=True,
        )
    print(f"[TIMER] append_triplets_csv: {time.time() - t0:.1f}s", flush=True)
    return scores

