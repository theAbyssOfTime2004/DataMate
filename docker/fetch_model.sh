#!/usr/bin/env bash
# Download Qwen3-14B-FP8 at a fixed revision into docker/models/ (not in git) and check
# every weight file against the sha256 HuggingFace lists for that revision.
#   bash docker/fetch_model.sh                # from HuggingFace
#   SOURCE=modelscope bash docker/fetch_model.sh   # same files from ModelScope (faster in Asia)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="${ROOT}/models/Qwen3-14B-FP8"
REPO="Qwen/Qwen3-14B-FP8"
REVISION="9a283b4a5efbc09ce247e0ae5b02b744739e525a"
SOURCE="${SOURCE:-huggingface}"
PY="${PY:-python}"
mkdir -p "${DEST}"

# File list with sha256 (LFS) and sizes for the pinned revision.
curl -sf --max-time 60 "https://huggingface.co/api/models/${REPO}/tree/${REVISION}" > "${DEST}/.hf_tree.json"

"${PY}" - "${DEST}" "${REPO}" "${REVISION}" "${SOURCE}" <<'PY'
import hashlib, json, sys, urllib.request
from pathlib import Path

dest, repo, rev, source = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
tree = json.loads((dest / ".hf_tree.json").read_text())
for item in tree:
    if item.get("type") != "file":
        continue
    name = item["path"]
    target = dest / name
    want = (item.get("lfs") or {}).get("oid")
    if target.is_file() and (not want or hashlib.sha256(target.read_bytes()).hexdigest() == want):
        print("have", name)
        continue
    if source == "modelscope":
        url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{name}"
    else:
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
    print("get ", name, flush=True)
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 22):
            fh.write(chunk)
    tmp.replace(target)
bad = []
for item in tree:
    want = (item.get("lfs") or {}).get("oid")
    if want:
        h = hashlib.sha256()
        with open(dest / item["path"], "rb") as fh:
            while chunk := fh.read(1 << 24):
                h.update(chunk)
        ok = h.hexdigest() == want
        print("OK " if ok else "BAD", item["path"])
        bad += [] if ok else [item["path"]]
sys.exit(1 if bad else 0)
PY
rm -f "${DEST}/.hf_tree.json"
echo "Model ready at ${DEST} (revision ${REVISION})"
