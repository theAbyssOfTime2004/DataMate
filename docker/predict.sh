#!/usr/bin/env bash
# Offline entrypoint: start local vLLM, run predict, always leave a submission.jsonl.
# Paths match the usual organizer layout (/data read-only, /result writable).
set -euo pipefail

DATA_DIR="${DATAMATE_DATA_DIR:-/data}"
OUT_DIR="${DATAMATE_OUT_DIR:-/result}"
# /code in the image: this script, src/, models/, rules/, evals/ (organizer layout).
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${DATAMATE_MODEL_DIR:-${CODE_DIR}/models/Qwen3-14B-FP8}"
SERVED_NAME="${LLM_MODEL:-qwen3-14b}"
WORKERS="${DATAMATE_WORKERS:-16}"
TIME_BUDGET_S="${DATAMATE_TIME_BUDGET_S:-18900}"
TP_SIZE="${DATAMATE_TP_SIZE:-1}"  # 14B FP8 fits one 32 GB card; tp=1 needs no NCCL or big /dev/shm
# One model copy per GPU (data parallel): 2 x 5090 answer twice as many calls at once.
# Each copy computes the same way as a single-GPU server. 1 = use one GPU only.
DP_SIZE="${DATAMATE_DP_SIZE:-2}"
GPU_UTIL="${DATAMATE_GPU_UTIL:-0.90}"
MAX_SEQS="${DATAMATE_MAX_NUM_SEQS:-16}"
VLLM_PORT="${DATAMATE_VLLM_PORT:-8000}"
# A cold start (first torch.compile and CUDA graph capture of the image) took 10+ minutes
# on a slow rented 5090 box; vLLM's own engine wait is 600 s by default.
VLLM_WAIT_S="${DATAMATE_VLLM_WAIT_S:-1800}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
# Development only (model comparisons); the defaults are the submitted configuration.
REASONING_PARSER="${DATAMATE_REASONING_PARSER-qwen3}"
VLLM_EXTRA=()
if [[ -n "${DATAMATE_VLLM_EXTRA_ARGS:-}" ]]; then
  read -r -a VLLM_EXTRA <<< "${DATAMATE_VLLM_EXTRA_ARGS}"
fi

mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs" "${OUT_DIR}/work"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
# No nvcc in the runtime image, so FlashInfer cannot JIT its sampler; use the PyTorch one.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export LLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export LLM_MODEL="${SERVED_NAME}"
export LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
export LLM_DISABLE_THINKING="${LLM_DISABLE_THINKING:-true}"
# Same as the development .env (thinking retries can take minutes).
export LLM_TIMEOUT_S="${LLM_TIMEOUT_S:-300}"
# Agent fallback for questions the pipeline abstains on, as measured on 2026-11-12
# (train 7 right / 0 wrong, public 0.741 -> 0.744). Thinking adds up to 3072 output
# tokens per step, so the step budget keeps prompt + output inside 16384.
export AGENT_FALLBACK="${AGENT_FALLBACK:-true}"
export AGENT_THINKING="${AGENT_THINKING:-true}"
export AGENT_BUDGET_TOKENS="${AGENT_BUDGET_TOKENS:-11000}"
# New-term gate: a question about a rulebook row not in rules/known_rows.json (the train
# rows) leaves the fixed pipeline for the agent, else abstains (public 0.742 -> 0.743).
export NEW_TERM_GATE="${NEW_TERM_GATE:-true}"
# Code runs from /code/src (the files the logs reference); evals/ checks the submission.
export PYTHONPATH="${CODE_DIR}/src:${CODE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export DATAMATE_PROJECT_ROOT="${CODE_DIR}"
# The reference 5090 pair has no P2P (organizer guideline); vLLM then skips custom all-reduce.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

write_all_abstain() {
  DATAMATE_DATA_DIR="${DATA_DIR}" DATAMATE_OUT_DIR="${OUT_DIR}" python3 - <<'PY'
import json
import os
from pathlib import Path

data = Path(os.environ["DATAMATE_DATA_DIR"])
out = Path(os.environ["DATAMATE_OUT_DIR"])
out.mkdir(parents=True, exist_ok=True)
qpath = data / "questions.jsonl"
ids = []
if qpath.is_file():
    for line in qpath.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        ids.append(json.loads(line)["id"])
sub = out / "submission.jsonl"
with sub.open("w", encoding="utf-8") as fh:
    for qid in ids:
        fh.write(json.dumps({"id": qid, "type": "abstain"}, ensure_ascii=False) + "\n")
print(f"wrote all-abstain submission ({len(ids)} lines) -> {sub}")
PY
}

VLLM_PID=""
PREDICT_PID=""
cleanup() {
  if [[ -n "${PREDICT_PID}" ]] && kill -0 "${PREDICT_PID}" 2>/dev/null; then
    kill "${PREDICT_PID}" 2>/dev/null || true
    wait "${PREDICT_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
# PID 1 in the container: stop vLLM and exit on Ctrl+C / `docker stop`.
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: model dir missing: ${MODEL_DIR}" >&2
  write_all_abstain
  exit 0
fi

start_vllm() {  # dp: start vLLM with that many model copies, wait until it serves
  local dp="$1"
  echo "Starting vLLM (${SERVED_NAME}) on 127.0.0.1:${VLLM_PORT} tp=${TP_SIZE} dp=${dp} workers=${WORKERS} ..."
  vllm serve "${MODEL_DIR}" \
    --served-model-name "${SERVED_NAME}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --data-parallel-size "${dp}" \
    --max-model-len 16384 \
    --gpu-memory-utilization "${GPU_UTIL}" \
    --max-num-seqs "${MAX_SEQS}" \
    --seed 0 \
    --enable-prefix-caching \
    ${REASONING_PARSER:+--reasoning-parser "${REASONING_PARSER}"} \
    "${VLLM_EXTRA[@]}" \
    >>"${OUT_DIR}/vllm.log" 2>&1 &
  VLLM_PID=$!
  echo "Waiting for vLLM /v1/models (max ${VLLM_WAIT_S}s) ..."
  local elapsed=0
  while [[ "${elapsed}" -lt "${VLLM_WAIT_S}" ]]; do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM exited before becoming ready; see ${OUT_DIR}/vllm.log" >&2
      return 1
    fi
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null; then
      return 0
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo "ERROR: vLLM not ready within ${VLLM_WAIT_S}s" >&2
  return 1
}

stop_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  pkill -f "vllm serve" 2>/dev/null || true
  sleep 5
  VLLM_PID=""
}

ready=0
if start_vllm "${DP_SIZE}"; then
  ready=1
else
  stop_vllm
  # Second try: the same start again (compile caches written by the first try make it
  # faster), on one GPU when two were asked for.
  echo "Retrying the vLLM start with dp=1 ..." >&2
  if start_vllm 1; then
    ready=1
  fi
fi

if [[ "${ready}" -ne 1 ]]; then
  echo "ERROR: vLLM failed to start within ${VLLM_WAIT_S}s; writing all-abstain" >&2
  write_all_abstain
  exit 0
fi

echo "vLLM ready; running predict ..."
set +e
# Run in the background and `wait`, so INT/TERM traps fire while predict is running.
python3 -m datamate.predict \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --workers "${WORKERS}" \
  --time-budget-s "${TIME_BUDGET_S}" &
PREDICT_PID=$!
wait "${PREDICT_PID}"
predict_rc=$?
PREDICT_PID=""
set -e

cleanup
trap - EXIT

exit "${predict_rc}"
