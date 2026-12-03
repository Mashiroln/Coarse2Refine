#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 CHECKPOINT_DIR MEDIA_ROOT" >&2
    exit 2
fi
model=$(realpath "$1")
media=$(realpath "$2")
[[ -f "$model/config.json" && -d "$media" ]]
gpu_list=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
IFS=, read -r -a gpus <<< "$gpu_list"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=false
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for i in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$i]}" vllm serve "$model" \
        --host 127.0.0.1 --port "$((${START_PORT:-8192} + i))" --served-model-name c2r \
        --allowed-local-media-path "$media" --tensor-parallel-size 1 --enable-prefix-caching \
        --max-model-len "${MAX_MODEL_LEN:-8192}" --max-num-seqs "${MAX_NUM_SEQS:-32}" \
        --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-8192}" --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
        --mm-processor-kwargs '{"min_pixels":65536,"max_pixels":262144}' &
    pids+=("$!")
done
wait -n
