#!/usr/bin/env bash
# Full offline run on a rented 2 x 5090 box, as the competition machine runs the image:
# same base image (vllm/vllm-openai:v0.32.0), same install step as docker/Dockerfile,
# same entrypoint (docker/predict.sh), fresh caches (no LLM / mapping cache from dev).
#
#   bash vast_predict.sh /workspace/public_test /workspace/out/public_run1
#
# Env: DATAMATE_DP_SIZE (default 2), DATAMATE_WORKERS (default 16), MODEL_DIR.
# Afterwards copy the out dir back (scp -r) and compare / score it locally.
set -euo pipefail

DATA_DIR="${1:?usage: vast_predict.sh <split_dir> <out_dir>}"
OUT_DIR="${2:?usage: vast_predict.sh <split_dir> <out_dir>}"
REPO="${REPO:-/workspace/datamate}"
MODEL_DIR="${MODEL_DIR:-/models/Qwen3-14B-FP8}"

[[ -f "${DATA_DIR}/questions.jsonl" ]] || { echo "no questions.jsonl in ${DATA_DIR}" >&2; exit 1; }
[[ -f "${MODEL_DIR}/config.json" ]] || { echo "no model in ${MODEL_DIR}; run vast_serve.sh once" >&2; exit 1; }
if [[ -e "${OUT_DIR}" ]]; then
  echo "${OUT_DIR} exists; give a new out dir (caches must start empty)" >&2
  exit 1
fi

# Same install as the Dockerfile: dependencies once per box, the package itself every
# time (a newly uploaded bundle replaces the installed code).
if ! python3 -m pip show datamate >/dev/null 2>&1; then
  (cd "${REPO}" && python3 -m pip install --no-cache-dir -c docker/constraints.txt .)
else
  (cd "${REPO}" && python3 -m pip install --no-cache-dir --no-deps --force-reinstall .)
fi
python3 -c "import duckdb, vllm, datamate; print('vllm', vllm.__version__)"

# The measurement server (vast_serve.sh) holds the GPUs.
pkill -f "vllm serve" 2>/dev/null || true
pkill -f "cloudflared tunnel" 2>/dev/null || true
sleep 5

mkdir -p "${OUT_DIR}"
export DATAMATE_PROJECT_ROOT="${REPO}"
# As in the image (PYTHONPATH=/app): predict checks the submission with evals/.
export PYTHONPATH="${REPO}"
export DATAMATE_DATA_DIR="${DATA_DIR}"
export DATAMATE_OUT_DIR="${OUT_DIR}"
export DATAMATE_MODEL_DIR="${MODEL_DIR}"
export DATAMATE_DP_SIZE="${DATAMATE_DP_SIZE:-2}"
export DATAMATE_WORKERS="${DATAMATE_WORKERS:-16}"
# No network on the competition machine: nothing may be fetched at run time.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

start="$(date +%s)"
bash "${REPO}/docker/predict.sh" 2>&1 | tee "${OUT_DIR}/predict_stdout.log"
end="$(date +%s)"
echo "wall_s=$((end - start))" | tee -a "${OUT_DIR}/predict_stdout.log"
wc -l "${OUT_DIR}/submission.jsonl"
