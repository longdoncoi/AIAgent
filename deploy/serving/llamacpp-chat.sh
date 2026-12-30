#!/usr/bin/env bash
# Launch CPU/Edge chat inference with llama.cpp server
set -euo pipefail

MODEL_PATH=${1:-"./models/qwen2.5-14b-instruct-q4_k_m.gguf"}
PORT=${2:-8080}
THREADS=${3:-8}
CTX_SIZE=${4:-8192}

N_GPU_LAYERS=${5:-0}
MODEL_ALIAS=${MODEL_ALIAS:-"llama-server"}
API_KEY=${6:-${LLAMA_API_KEY:-""}}

echo "Starting llama-server (chat) with model: ${MODEL_PATH} (alias=${MODEL_ALIAS}) on port: ${PORT}..."

EXTRA_ARGS=()
if [[ -n "${API_KEY}" ]]; then
    EXTRA_ARGS+=(--api-key "${API_KEY}")
fi

exec llama-server \
    --model "${MODEL_PATH}" \
    --alias "${MODEL_ALIAS}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --threads "${THREADS}" \
    --ctx-size "${CTX_SIZE}" \
    --n-gpu-layers "${N_GPU_LAYERS}" \
    --jinja \
    "${EXTRA_ARGS[@]}"
