#!/usr/bin/env bash
# Download a model at a fixed HuggingFace revision onto a rented box, fast:
# files from ModelScope with 16 connections (HuggingFace is slow from many hosts),
# each LFS file checked against the sha256 HuggingFace lists for that revision.
#   bash vast_fetch.sh Qwen/Qwen3.5-9B /models/Qwen3.5-9B [revision] [modelscope_repo]
set -euo pipefail

REPO="${1:?usage: vast_fetch.sh <hf_repo> <dest> [revision] [modelscope_repo]}"
DEST="${2:?usage: vast_fetch.sh <hf_repo> <dest> [revision] [modelscope_repo]}"
REV="${3:-main}"
MS_REPO="${4:-${REPO}}"
mkdir -p "${DEST}"
command -v aria2c >/dev/null || { timeout 300 apt-get update -q >/dev/null 2>&1; timeout 300 apt-get install -y -q aria2 >/dev/null 2>&1; } || true
get() {  # url dir file connections
  if command -v aria2c >/dev/null; then
    aria2c -x"$4" -s"$4" -k1M --summary-interval=0 --console-log-level=warn --allow-overwrite=true       -d "$2" -o "$3" "$1"
  else
    curl -sfL --retry 3 -o "$2/$3" "$1"
  fi
}

if [[ -n "${MANIFEST:-}" && -f "${MANIFEST}/files.txt" ]]; then
  # Hosts that cannot reach HuggingFace (mainland China): the file list with sha256 and the
  # small text files were fetched from HuggingFace beforehand (deploy/pack_vast.sh).
  tr -d "" < "${MANIFEST}/files.txt" > "${DEST}/.files.txt"  # lists written on Windows end in CRLF
  (cd "${MANIFEST}/files" && find . -type f) | while read -r f; do
    mkdir -p "$(dirname "${DEST}/${f}")"
    cp "${MANIFEST}/files/${f}" "${DEST}/${f}"
  done
else
  curl -sf --max-time 60 "https://huggingface.co/api/models/${REPO}/tree/${REV}?recursive=true" > "${DEST}/.hf_tree.json"
  python3 - "${DEST}" > "${DEST}/.files.txt" <<'PY'
import json, sys
for f in json.load(open(sys.argv[1] + "/.hf_tree.json")):
    if f.get("type") == "file":
        print(f["path"], (f.get("lfs") or {}).get("oid") or "-", f["size"])
PY
fi

while read -r name sha size; do
  if [[ -f "${DEST}/${name}" && "$(stat -c %s "${DEST}/${name}")" == "${size}" ]]; then
    continue
  fi
  mkdir -p "$(dirname "${DEST}/${name}")"
  if [[ "${sha}" == "-" ]]; then
    # Small text files (configs, templates): straight from HuggingFace at the revision, so
    # they match the listed size exactly.
    curl -sfL --max-time 300 -o "${DEST}/${name}" "https://huggingface.co/${REPO}/resolve/${REV}/${name}"
    continue
  fi
  dir="$(dirname "${DEST}/${name}")"
  if ! get "https://www.modelscope.cn/models/${MS_REPO}/resolve/master/${name}" "${dir}" "$(basename "${name}")" 16; then
    echo "ModelScope failed for ${name}; HuggingFace instead" >&2
    get "https://huggingface.co/${REPO}/resolve/${REV}/${name}" "${dir}" "$(basename "${name}")" 8
  fi
done < "${DEST}/.files.txt"

bad=0
while read -r name sha size; do
  got_size="$(stat -c %s "${DEST}/${name}")"
  if [[ "${got_size}" != "${size}" ]]; then echo "BAD size ${name}"; bad=1; continue; fi
  if [[ "${sha}" != "-" ]]; then
    got="$(sha256sum "${DEST}/${name}" | cut -d' ' -f1)"
    if [[ "${got}" == "${sha}" ]]; then echo "OK ${name}"; else echo "BAD sha ${name}"; bad=1; fi
  fi
done < "${DEST}/.files.txt"
[[ "${bad}" == 0 ]] && echo "ALL_OK ${REPO} -> ${DEST}" || { echo "FAILED"; exit 1; }
