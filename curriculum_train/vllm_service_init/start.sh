model_path=$1
run_id=$2
export VLLM_DISABLE_COMPILE_CACHE=1

# N 张物理卡，一卡一个工具 vLLM 进程；奖励端 ThreadPoolExecutor 对 N 路 HTTP 并行（原 2 路为 N=2）
_GPU_RAW="${AGENT0_VLLM_GPUS:-${AGENT0_GPUS:-0,1}}"
IFS=',' read -ra _GPU_ARR <<< "${_GPU_RAW// /}"
_GPU_CLEAN=()
for g in "${_GPU_ARR[@]}"; do
  g="${g// /}"
  [[ -n "${g}" ]] && _GPU_CLEAN+=("${g}")
done
num=${#_GPU_CLEAN[@]}
if (( num < 1 )); then
  echo "start.sh: need at least one GPU in AGENT0_VLLM_GPUS or AGENT0_GPUS; got '${_GPU_RAW}'" >&2
  exit 1
fi

BASE_DEFAULT="${AGENT0_CURRICULUM_TOOL_BASE_PORT:-5020}"
P0="${AGENT0_MATH_VLLM_PORT0:-${BASE_DEFAULT}}"
P1="${AGENT0_MATH_VLLM_PORT1:-$((P0 + 1))}"

if [[ -n "${AGENT0_CURRICULUM_TOOL_PORTS:-}" ]]; then
  IFS=',' read -ra _PORT_ARR <<< "${AGENT0_CURRICULUM_TOOL_PORTS// /}"
  _PORT_CLEAN=()
  for p in "${_PORT_ARR[@]}"; do
    p="${p// /}"
    [[ -n "${p}" ]] && _PORT_CLEAN+=("${p}")
  done
  if (( ${#_PORT_CLEAN[@]} != num )); then
    echo "start.sh: AGENT0_CURRICULUM_TOOL_PORTS (${#_PORT_CLEAN[@]} ports) must match GPU count (${num})" >&2
    exit 1
  fi
elif (( num == 2 )); then
  _PORT_CLEAN=("${P0}" "${P1}")
else
  b="${AGENT0_CURRICULUM_TOOL_BASE_PORT:-5020}"
  _PORT_CLEAN=()
  for ((i = 0; i < num; i++)); do
    _PORT_CLEAN+=("$((b + i))")
  done
fi

# 与 Med curriculum_train_dxl 对齐：VLLM_GPU_MEM_UTIL 默认 0.2；max_model_len / tool max_tokens 由环境传入 start_vllm_server_tool.py
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.2}"
export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-6144}"
export VLLM_TOOL_MAX_TOKENS="${VLLM_TOOL_MAX_TOKENS:-1024}"
echo "vLLM tool server: ${num} workers, GPUs=[${_GPU_CLEAN[*]}] ports=[${_PORT_CLEAN[*]}] gpu_mem_util=${VLLM_GPU_MEM_UTIL} VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN} VLLM_TOOL_MAX_TOKENS=${VLLM_TOOL_MAX_TOKENS}"

_ports_csv=""
for ((i = 0; i < num; i++)); do
  [[ -n "${_ports_csv}" ]] && _ports_csv+=","
  _ports_csv+="${_PORT_CLEAN[i]}"
done
echo "数学工具 vLLM 端口列表: ${_ports_csv} (Ray 内 curriculum_reward 读 AGENT0_CURRICULUM_TOOL_PORTS，由 curriculum_train 在 start 后 export)"

# V1 引擎在初始化时会做显存画像；同机多进程并发启动或他处释放显存会触发
# AssertionError: Initial free memory ... current free memory ...（见 vllm v1 worker）
# 默认用 V0 引擎；需要 V1 时 export AGENT0_MATH_VLLM_USE_V1=1
export VLLM_USE_V1="${AGENT0_MATH_VLLM_USE_V1:-0}"

wait_vllm_tcp() {
  local port="$1"
  local pid="$2"
  local logf="/tmp/vllm_${port}_${run_id}.log"
  local deadline=$((SECONDS + 600))
  while ((SECONDS < deadline)); do
    if python3 -c "import socket; s=socket.socket(); s.settimeout(1.0); s.connect(('127.0.0.1', int('${port}'))); s.close()" 2>/dev/null; then
      echo "vLLM 端口 ${port} 已可连"
      return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "❌ vLLM PID ${pid} 已退出，请查 ${logf}" >&2
      return 1
    fi
    sleep 2
  done
  echo "❌ 等待端口 ${port} 超时" >&2
  return 1
}

AGENT0_MATH_VLLM_PID_FILE="/tmp/agent0_math_vllm_pids_${run_id}.txt"
pids=()
for ((i = 0; i < num; i++)); do
  gpu="${_GPU_CLEAN[i]}"
  port="${_PORT_CLEAN[i]}"
  CUDA_VISIBLE_DEVICES=${gpu} setsid python vllm_service_init/start_vllm_server_tool.py --port "${port}" --model_path "${model_path}" --gpu_mem_util "${VLLM_GPU_MEM_UTIL}" >"/tmp/vllm_${port}_${run_id}.log" 2>&1 &
  pid=$!
  pids+=("${pid}")
  echo "vLLM服务 (端口${port}, GPU ${gpu}) 启动，PID: ${pid}"
  sleep 2
  wait_vllm_tcp "${port}" "${pid}" || exit 1
done

printf '%s\n' "${pids[@]}" >"${AGENT0_MATH_VLLM_PID_FILE}"
echo "数学工具 vLLM PID 文件: ${AGENT0_MATH_VLLM_PID_FILE}"

printf '%s\n' "${_ports_csv}" >"/tmp/agent0_curriculum_tool_ports_${run_id}.txt"
echo "端口列表已写入 /tmp/agent0_curriculum_tool_ports_${run_id}.txt (供 export AGENT0_CURRICULUM_TOOL_PORTS)"
