#!/usr/bin/env bash
# Serve the LLM on a rented vast.ai box for local measurements (stand-in for Colab/Modal).
#
# Instance: image vllm/vllm-openai:v0.32.0 (same base as docker/Dockerfile), SSH launch
# mode, disk >= 100 GB. Then, in the SSH shell, type your own key (the LLM_API_KEY of the
# local .env; never paste it anywhere else):
#
#   read -rs VLLM_API_KEY && export VLLM_API_KEY
#   bash vast_serve.sh
#
# It downloads Qwen3-14B-FP8 once to /models, serves it as "qwen3-14b" with the flags of
# docker/predict.sh, and prints the tunnel URL to put in the local .env as LLM_BASE_URL.
# DP_SIZE=1 serves from one GPU only (default: one copy per GPU).
set -euo pipefail

: "${VLLM_API_KEY:?type the LLM_API_KEY of your local .env: read -rs VLLM_API_KEY && export VLLM_API_KEY}"
# A stray key press before the paste (arrow keys send ESC [ B) would become part of the key.
VLLM_API_KEY="$(printf '%s' "${VLLM_API_KEY}" | sed -E 's/\x1b\[[0-9;]*[A-Za-z~]//g' | tr -cd '[:graph:]')"
export VLLM_API_KEY
MODEL_DIR="${MODEL_DIR:-/models/Qwen3-14B-FP8}"
GPUS="$(nvidia-smi -L | wc -l)"
DP_SIZE="${DP_SIZE:-${GPUS}}"
LOG_DIR="${LOG_DIR:-/root}"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "Downloading Qwen/Qwen3-14B-FP8 -> ${MODEL_DIR} ..."
  python3 -m pip install -q "huggingface_hub[hf_transfer]"
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 - "${MODEL_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(repo_id="Qwen/Qwen3-14B-FP8", local_dir=sys.argv[1])
print("downloaded", sys.argv[1])
PY
fi

pkill -f "vllm serve" 2>/dev/null || true
echo "Starting vLLM dp=${DP_SIZE} ..."
nohup vllm serve "${MODEL_DIR}" \
  --served-model-name qwen3-14b \
  --host 127.0.0.1 \
  --port 8000 \
  --api-key "${VLLM_API_KEY}" \
  --data-parallel-size "${DP_SIZE}" \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 \
  --seed 0 \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  >"${LOG_DIR}/vllm.log" 2>&1 &

for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then
    echo "vLLM is up"
    break
  fi
  if ! pgrep -f "vllm serve" >/dev/null; then
    tail -n 40 "${LOG_DIR}/vllm.log"
    echo "vLLM exited (log above). With DP_SIZE=${DP_SIZE} failing, try: DP_SIZE=1 bash vast_serve.sh" >&2
    exit 1
  fi
  sleep 5
done
curl -sf http://127.0.0.1:8000/health >/dev/null || { tail -n 40 "${LOG_DIR}/vllm.log"; exit 1; }

if [[ "${KEEP_TUNNEL:-0}" == 1 ]] && pgrep -f "cloudflared tunnel" >/dev/null; then
  echo "Tunnel kept:"
  grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "${LOG_DIR}/tunnel.log" | head -n 1
  exit 0
fi
if [[ ! -x /root/cloudflared ]]; then
  curl -sL -o /root/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /root/cloudflared
fi
pkill -f "cloudflared tunnel" 2>/dev/null || true
nohup /root/cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate \
  >"${LOG_DIR}/tunnel.log" 2>&1 &
url=""
for _ in $(seq 1 30); do
  sleep 2
  url="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "${LOG_DIR}/tunnel.log" | head -n 1 || true)"
  [[ -n "${url}" ]] && break
done
echo
echo "Put this in the local .env:"
echo "LLM_BASE_URL=${url}/v1"
echo "Logs: ${LOG_DIR}/vllm.log ${LOG_DIR}/tunnel.log   Stop: pkill -f 'vllm serve'; pkill -f cloudflared"
