model_path=$1
run_id=$2
export VLLM_DISABLE_COMPILE_CACHE=1

# 使用setsid创建新的进程组，便于后续清理
CUDA_VISIBLE_DEVICES=0 setsid python vllm_service_init/start_vllm_server_med_eval.py --port 5000 --model_path $model_path > /tmp/vllm_5000_${run_id}.log 2>&1 &
VLLM_PID_0=$!
echo "vLLM服务 (端口5000) 启动，PID: $VLLM_PID_0"

CUDA_VISIBLE_DEVICES=1 setsid python vllm_service_init/start_vllm_server_med_eval.py --port 5001 --model_path $model_path > /tmp/vllm_5001_${run_id}.log 2>&1 &
VLLM_PID_1=$!
echo "vLLM服务 (端口5001) 启动，PID: $VLLM_PID_1"

PID_FILE="/tmp/vllm_pids_${run_id}.txt"
printf '%s\n' "${VLLM_PID_0}" "${VLLM_PID_1}" > "${PID_FILE}"
echo "vLLM PIDs -> ${PID_FILE}"

# CUDA_VISIBLE_DEVICES=6 setsid python vllm_service_init/start_vllm_server_tool.py --port 5002 --model_path $model_path > /tmp/vllm_5002_${run_id}.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 setsid python vllm_service_init/start_vllm_server_tool.py --port 5003 --model_path $model_path > /tmp/vllm_5003_${run_id}.log 2>&1 &

# 等待服务启动
sleep 2