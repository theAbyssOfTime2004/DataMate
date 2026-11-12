#!/usr/bin/env bash
# Local (Git Bash): pack code and data for the rented box into dist/vast/.
#   bash deploy/pack_vast.sh
# Upload (vast.ai shows the ssh port and host on the instance card):
#   scp -P <port> dist/vast/*.tar.gz root@<host>:/workspace/
# On the box:
#   cd /workspace && for f in *.tar.gz; do tar xzf "$f"; done
# The bundles hold competition data: keep them on the rented box only, and Destroy the
# instance when done.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${ROOT}/.venv/Scripts/python.exe"
[[ -x "${PY}" ]] || PY=python3
DATA_ROOT="${DATA_ROOT:-D:/zaloaic}"
OUT="${ROOT}/dist/vast"
rm -rf "${OUT}"
mkdir -p "${OUT}/stage"
# Model manifests (sha256 per file, made once): kept in dist/ and copied in.
[[ -f "${ROOT}/dist/manifests.tar.gz" ]] && cp "${ROOT}/dist/manifests.tar.gz" "${OUT}/"

# Code: what the Dockerfile copies, plus deploy/ (no weights, caches, runs or .env).
mkdir -p "${OUT}/stage/datamate"
(cd "${ROOT}" && tar cf - --exclude='__pycache__' --exclude='docker/models' \
  pyproject.toml README.md src evals rules docker deploy) | (cd "${OUT}/stage/datamate" && tar xf -)
tar czf "${OUT}/datamate.tar.gz" -C "${OUT}/stage" datamate

# Data: the whole public split, and the val + holdout shops of train (scored locally).
tar czf "${OUT}/public_test.tar.gz" -C "${DATA_ROOT}" --exclude='answers.jsonl' public_test
"${PY}" "${ROOT}/evals/make_subsplit.py" --src train --subset val --out "${OUT}/stage/train_val"
"${PY}" "${ROOT}/evals/make_subsplit.py" --src train --subset holdout_family --out "${OUT}/stage/train_holdout"
"${PY}" "${ROOT}/evals/make_subsplit.py" --src train --subset dev --out "${OUT}/stage/train_dev"
# Agent bench (deploy/vast_bench.sh): BENCH_IDS is a JSON list of train question ids.
if [[ -n "${BENCH_IDS:-}" ]]; then
  "${PY}" "${ROOT}/evals/make_subsplit.py" --src train --ids "${BENCH_IDS}" --out "${OUT}/stage/train_bench"
  tar czf "${OUT}/train_bench.tar.gz" -C "${OUT}/stage" train_bench
fi
tar czf "${OUT}/train_val.tar.gz" -C "${OUT}/stage" train_val
tar czf "${OUT}/train_dev.tar.gz" -C "${OUT}/stage" train_dev
tar czf "${OUT}/train_holdout.tar.gz" -C "${OUT}/stage" train_holdout
rm -rf "${OUT}/stage"
ls -lh "${OUT}"
