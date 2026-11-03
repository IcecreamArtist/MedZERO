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

import regex as re
from typing import Dict, List, Optional, Tuple
import json
from mathruler.grader import extract_boxed_content, grade_answer
import os
import time
import random
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.cluster import AgglomerativeClustering
import numpy as np

STORAGE_PATH = os.getenv("STORAGE_PATH","")

def _bleu_distance_matrix(sentences):
    n = len(sentences)
    dist = np.zeros((n, n))
    smoother = SmoothingFunction().method1
    for i in tqdm(range(n), desc="  - Calculating BLEU distance matrix", leave=False):
        for j in range(i, n):
            if i == j:
                score = 1.0
            else:
                ref = [sentences[j].split()]
                hyp = sentences[i].split()
                score = sentence_bleu(ref, hyp, smoothing_function=smoother)
            dist[i, j] = dist[j, i] = 1 - score
    return dist

def cluster_share_per_problem(
        problems,
        distance_threshold: float = 0.5,
        linkage: str = "average"):
    if not problems:
        return []
    cap = int(os.environ.get("AGENT0_CURR_REWARD_MAX_CLUSTER", "0") or "0")
    if cap > 0 and len(problems) > cap:
        print(
            f"[curriculum_reward] skip BLEU clustering: batch {len(problems)} > AGENT0_CURR_REWARD_MAX_CLUSTER={cap} "
            "(zero cluster penalty; saves host RAM)",
            flush=True,
        )
        return [0.0] * len(problems)
    print('start clustering')
    start_time = time.time()
    dist_mat = _bleu_distance_matrix(problems)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="precomputed",
        linkage=linkage
    )
    labels = clustering.fit_predict(dist_mat)
    print(f'end clustering, time: {time.time() - start_time}')
    total = len(problems)
    cluster_size = Counter(labels)
    cluster_ratio = {lab: sz / total for lab, sz in cluster_size.items()}

    proportions = [cluster_ratio[lab] for lab in labels]
    return proportions

def generate_temp_filename(prefix="temp", suffix=".json"):
    timestamp = int(time.time() * 1000)
    rand_part = random.randint(0, 99999)
    return f"{STORAGE_PATH}/temp_results/{prefix}_{timestamp}_{rand_part}{suffix}"
def split_list(lst, n=2):  # 改为2个服务器
    k, m = divmod(len(lst), n)
    return [lst[i*k + min(i, m):(i+1)*k + min(i+1, m)] for i in range(n)]

os.environ["NO_PROXY"] = "0.0.0.0,127.0.0.1,localhost"

# 客户端勿连 0.0.0.0（多数系统会 Connection refused）；工具 vLLM 监听 0.0.0.0 时用环回访问
_CURRICULUM_TOOL_HOST = os.environ.get("AGENT0_CURRICULUM_TOOL_HOST", "127.0.0.1")
# 端口列表：优先 AGENT0_CURRICULUM_TOOL_PORTS（与 start.sh 写入 / N 路并行一致）；否则回退 PORT0/PORT1（双机）
def _tool_ports() -> List[int]:
    explicit = os.environ.get("AGENT0_CURRICULUM_TOOL_PORTS", "").strip()
    if explicit:
        ports = [int(x.strip()) for x in explicit.split(",") if x.strip()]
        if ports:
            return ports
    p0 = int(os.environ.get("AGENT0_MATH_VLLM_PORT0", os.environ.get("AGENT0_CURRICULUM_TOOL_BASE_PORT", "5020")))
    p1 = int(os.environ.get("AGENT0_MATH_VLLM_PORT1", str(p0 + 1)))
    return [p0, p1]
# /hello 整批多轮工具调用；默认 4h 读超时；AGENT0_CURRICULUM_TOOL_HTTP_TIMEOUT 覆盖（秒）
_TOOL_HTTP_READ_TIMEOUT = float(os.environ.get("AGENT0_CURRICULUM_TOOL_HTTP_TIMEOUT", "14400"))
_TOOL_HTTP_CONNECT_TIMEOUT = float(os.environ.get("AGENT0_CURRICULUM_TOOL_CONNECT_TIMEOUT", "30"))
_TOOL_FAIL_HARD = os.environ.get("AGENT0_CURRICULUM_TOOL_FAIL_HARD", "").strip().lower() in ("1", "true", "yes")


def fetch(index, i):
    ports = _tool_ports()
    port = ports[index]
    base = f"http://{_CURRICULUM_TOOL_HOST}:{port}/hello"
    # 路径必须走 params，避免 query 未编码导致截断或与 Flask 解析不一致
    response = requests.get(
        base,
        params={"name": i},
        timeout=(_TOOL_HTTP_CONNECT_TIMEOUT, _TOOL_HTTP_READ_TIMEOUT),
    )
    response.raise_for_status()
    return True


def _fallback_results_for_shard(shard: List[Dict]) -> List[Dict]:
    """工具 vLLM 超时/失败时保持与正常结果同结构，避免 Ray 训练中断。"""
    out: List[Dict] = []
    for item in shard:
        out.append(
            {
                "question": (item.get("question") or "") or "",
                "answer": (item.get("answer") or "") or "",
                "score": 0.0,
                "all_outputs": [],
                "extracted_results": [],
                "error": "tool_server_unavailable_or_timeout",
            }
        )
    return out


def _fetch_shard_safe(index: int, path: str) -> Tuple[int, Optional[str], Optional[BaseException]]:
    try:
        fetch(index, path)
        return index, path.replace(".json", "_results.json"), None
    except BaseException as e:
        return index, None, e


def generate_results(data):
    ports = _tool_ports()
    num_servers = len(ports)
    datas = split_list(data, num_servers)
    random_names = [generate_temp_filename(prefix=f"temp_{i}", suffix=".json") for i in range(num_servers)]
    for i in range(num_servers):
        with open(random_names[i], "w") as f:
            json.dump(datas[i], f, indent=4)

    shard_errors: Dict[int, BaseException] = {}
    result_paths: Dict[int, str] = {}

    with ThreadPoolExecutor(max_workers=num_servers) as executor:
        futs = [executor.submit(_fetch_shard_safe, i, random_names[i]) for i in range(num_servers)]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="  - Servers processing"):
            idx, rpath, err = fut.result()
            if err is not None:
                shard_errors[idx] = err
                print(
                    f"[curriculum_reward] shard {idx}/{num_servers} tool HTTP error "
                    f"({type(err).__name__}: {err})",
                    flush=True,
                )
            else:
                assert rpath is not None
                result_paths[idx] = rpath

    final_results: List[Dict] = []
    for i in tqdm(range(num_servers), desc="  - Reading result files", leave=False):
        if i in shard_errors:
            ex = shard_errors[i]
            print(
                f"[curriculum_reward] shard {i}: fallback rewards for {len(datas[i])} items "
                f"(no train abort; set AGENT0_CURRICULUM_TOOL_FAIL_HARD=1 to raise)",
                flush=True,
            )
            if _TOOL_FAIL_HARD:
                raise ex
            final_results.extend(_fallback_results_for_shard(datas[i]))
        else:
            rpath = result_paths[i]
            try:
                with open(rpath, "r") as f:
                    final_results.extend(json.load(f))
                os.remove(rpath)
            except (OSError, json.JSONDecodeError) as ex:
                print(
                    f"[curriculum_reward] shard {i} results unreadable ({type(ex).__name__}: {ex}); fallback",
                    flush=True,
                )
                if _TOOL_FAIL_HARD:
                    raise
                final_results.extend(_fallback_results_for_shard(datas[i]))
        try:
            if os.path.isfile(random_names[i]):
                os.remove(random_names[i])
        except OSError:
            pass

    return final_results

# 不会被调用
def format_reward(predict: str) -> float:
    pattern = re.compile(r"<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
    format_match = re.fullmatch(pattern, predict)
    return 1.0 if format_match else 0.0

# 不会被调用
def accuracy_reward(predict: str, ground_truth: str) -> float:
    answer = extract_boxed_content(predict)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0

def calculate_tool_reward(predict: str, weight: float = 0.05, cap: int = 4) -> float:
    if not predict:
        return 0.0

    tool_call_count = len(re.findall(r"```output", predict))

    capped_calls = min(tool_call_count, cap)

    return capped_calls * weight


def compute_score(predicts: List[str], ground_truths: List[str], format_weight: float = 0.1, file_path: str = "") -> List[Dict[str, float]]:
    results = []
    with open('test.json','w') as f:
        json.dump(predicts,f,indent=4)
    for i in tqdm(range(len(predicts)), desc=" - Parsing predictions"):
        questions = re.findall(r"<question>(.*?)</question>", predicts[i], re.DOTALL)
        answers = extract_boxed_content(predicts[i])
        if questions and answers:
            try:
                question = questions[-1].strip()
                answer = answers[-1].strip()
                results.append({"question": question, "answer": answer})
            except:
                results.append({"question": "", "answer": ""})
        else:
            results.append({"question": "", "answer": ""})

    final_results = generate_results(results)
    penalty = cluster_share_per_problem([result['question'] for result in final_results], distance_threshold=0.5)
    assert len(penalty) == len(final_results)
    scores = []
    for i in tqdm(range(len(final_results)), desc=" - Calculating final scores"):
        final_score = (min(final_results[i]["score"],1-final_results[i]["score"]) if final_results[i]['question'] else -1)-penalty[i]+calculate_tool_reward(predicts[i])
        scores.append({"overall": final_score,"format": 1 if final_results[i]['question'] else 0,"accuracy": penalty[i],"tool_reward": calculate_tool_reward(predicts[i])})
    return scores