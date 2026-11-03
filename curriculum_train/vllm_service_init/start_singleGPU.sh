model_path=$1
run_id=$2
export VLLM_DISABLE_COMPILE_CACHE=1

# 使用setsid创建新的进程组，便于后续清理
# CUDA_VISIBLE_DEVICES=0 setsid python vllm_service_init/start_vllm_server_tool.py --port 5000 --model_path $model_path > /tmp/vllm_5000_${run_id}.log 2>&1 &
# VLLM_PID_0=$!
# echo "vLLM服务 (端口5000) 启动，PID: $VLLM_PID_0"

_GPU_PAIR="${AGENT0_VLLM_GPUS:-${AGENT0_GPUS:-0,1}}"
IFS=',' read -r _SG0 VLLM_SINGLE_GPU <<< "${_GPU_PAIR// /}"
VLLM_SINGLE_GPU="${VLLM_SINGLE_GPU:-1}"
CUDA_VISIBLE_DEVICES=${VLLM_SINGLE_GPU} setsid python vllm_service_init/start_vllm_server_tool.py --port 5001 --model_path $model_path > /tmp/vllm_5001_${run_id}.log 2>&1 &
VLLM_PID_1=$!
echo "vLLM服务 (端口5001, GPU ${VLLM_SINGLE_GPU}) 启动，PID: $VLLM_PID_1"

AGENT0_MATH_VLLM_PID_FILE="/tmp/agent0_math_vllm_pids_${run_id}.txt"
printf '%s\n' "${VLLM_PID_1}" > "${AGENT0_MATH_VLLM_PID_FILE}"
echo "数学工具 vLLM PID 文件: ${AGENT0_MATH_VLLM_PID_FILE}"

# CUDA_VISIBLE_DEVICES=6 setsid python vllm_service_init/start_vllm_server_tool.py --port 5002 --model_path $model_path > /tmp/vllm_5002_${run_id}.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 setsid python vllm_service_init/start_vllm_server_tool.py --port 5003 --model_path $model_path > /tmp/vllm_5003_${run_id}.log 2>&1 &

# 等待服务启动
sleep 2