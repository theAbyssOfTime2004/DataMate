#!/usr/bin/env bash
# Full offline run on a rented 2 x 5090 box, as the competition machine runs the image:
# same base image (vllm/vllm-openai:v0.32.0), the Dockerfile's /code layout and install
# step, the same entrypoint (/code/predict.sh), fresh caches.
#
#   bash vast_predict.sh /workspace/public_test /workspace/out/public_run1
#
# The repo bundle is expected at /workspace/datamate and the weights at MODEL_DIR.
# Afterwards copy the out dir back (scp -r) and compare / score it locally.
set -euo pipefail

DATA_DIR="${1:?usage: vast_predict.sh <split_dir> <out_dir>}"
OUT_DIR="${2:?usage: vast_predict.sh <split_dir> <out_dir>}"
REPO="${REPO:-/workspace/datamate}"
MODEL_DIR="${MODEL_DIR:-/models/Qwen3-14B-FP8}"

[[ -f "${DATA_DIR}/questions.jsonl" ]] || { echo "no questions.jsonl in ${DATA_DIR}" >&2; exit 1; }
[[ -f "${MODEL_DIR}/config.json" ]] || { echo "no model in ${MODEL_DIR}" >&2; exit 1; }
if [[ -e "${OUT_DIR}" ]]; then
  echo "${OUT_DIR} exists; give a new out dir (caches must start empty)" >&2
  exit 1
fi

# /code as the Dockerfile builds it (weights linked, not copied).
rm -rf /code
mkdir -p /code/models
cp "${REPO}/docker/requirements.txt" /code/requirements.txt
ln -s "${MODEL_DIR}" /code/models/Qwen3-14B-FP8
cp -r "${REPO}/docker/code/training_code" /code/training_code
cp "${REPO}/docker/code/README.md" /code/README.md
cp "${REPO}/docker/predict.sh" /code/predict.sh
cp -r "${REPO}/rules" /code/rules
cp -r "${REPO}/evals" /code/evals
cp -r "${REPO}/src" /code/src
chmod +x /code/predict.sh
python3 -m pip install --no-cache-dir -q --timeout 30 -r /code/requirements.txt   || python3 -m pip install --no-cache-dir -q -i https://mirrors.aliyun.com/pypi/simple/ -r /code/requirements.txt
PYTHONPATH=/code/src:/code python3 -c "import duckdb, vllm, datamate.predict; print('ok vllm', vllm.__version__)"

# The measurement server (vast_serve.sh) holds the GPUs.
pkill -f "vllm serve" 2>/dev/null || true
pkill -f "cloudflared tunnel" 2>/dev/null || true
sleep 5

mkdir -p "${OUT_DIR}"
# Comparisons only: start from another run's caches (same box, same model), so calls whose
# prompt did not change reuse that run's answers and only the changed prompts reach the GPU.
if [[ -n "${SEED_CACHE_FROM:-}" ]]; then
  [[ -d "${SEED_CACHE_FROM}/work/cache" ]] || { echo "no cache in ${SEED_CACHE_FROM}" >&2; exit 1; }
  mkdir -p "${OUT_DIR}/work"
  cp -a "${SEED_CACHE_FROM}/work/cache" "${OUT_DIR}/work/cache"
  echo "seeded caches from ${SEED_CACHE_FROM}"
fi
# As the image's ENV (the scoring command runs: bash /code/predict.sh).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NCCL_P2P_DISABLE=1
export DATAMATE_DATA_DIR="${DATA_DIR}" DATAMATE_OUT_DIR="${OUT_DIR}"
export DATAMATE_MODEL_DIR=/code/models/Qwen3-14B-FP8  # the link above (any model under test)

start="$(date +%s)"
bash /code/predict.sh 2>&1 | tee "${OUT_DIR}/predict_stdout.log"
end="$(date +%s)"
echo "wall_s=$((end - start))" | tee -a "${OUT_DIR}/predict_stdout.log"
wc -l "${OUT_DIR}/submission.jsonl"
