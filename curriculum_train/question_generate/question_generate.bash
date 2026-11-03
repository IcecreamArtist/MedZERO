# load the model name from the command line
# 可选第 4 参数: 两张卡，逗号分隔，覆盖 AGENT0_GPUS（默认 0,1）
model_name=$1
num_samples=$2
save_name=$3
_GPU_PAIR="${4:-${AGENT0_GPUS:-0,1}}"
IFS=',' read -r G0 G1 <<< "${_GPU_PAIR// /}"
export VLLM_DISABLE_COMPILE_CACHE=1
CUDA_VISIBLE_DEVICES=${G0} python -m question_generate.question_generate --model $model_name --suffix 0 --num_samples $num_samples --save_name $save_name &
CUDA_VISIBLE_DEVICES=${G1} python -m question_generate.question_generate --model $model_name --suffix 1 --num_samples $num_samples --save_name $save_name &
# CUDA_VISIBLE_DEVICES=2 python -m question_generate.question_generate --model $model_name --suffix 2 --num_samples $num_samples --save_name $save_name &
# CUDA_VISIBLE_DEVICES=3 python -m question_generate.question_generate --model $model_name --suffix 3 --num_samples $num_samples --save_name $save_name &
# CUDA_VISIBLE_DEVICES=4 python -m question_generate.question_generate --model $model_name --suffix 4 --num_samples $num_samples --save_name $save_name &
# CUDA_VISIBLE_DEVICES=5 python -m question_generate.question_generate --model $model_name --suffix 5 --num_samples $num_samples --save_name $save_name &
# CUDA_VISIBLE_DEVICES=6 python -m question_generate.question_generate --model $model_name --suffix 6 --num_samples $num_samples --save_name $save_name &
# CUDA_VISIBLE_DEVICES=7 python -m question_generate.question_generate --model $model_name --suffix 7 --num_samples $num_samples --save_name $save_name &

wait
