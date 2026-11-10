#!/usr/bin/env bash
# Build, check and export the submission image (docker guideline sections 9-11).
#   bash docker/build.sh <team_name>        # lowercase team identifier
# Output in dist/submit/: zaic2026_datamate_<team>.tar.gz, its .md5, and the uncompressed
# .tar size in bytes (send all three to the organizers).
set -euo pipefail
set -o pipefail

TEAM="${1:?usage: docker/build.sh <team_name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="zaic2026_datamate_${TEAM}:final"
OUT="${ROOT}/dist/submit"
ARCHIVE="zaic2026_datamate_${TEAM}.tar.gz"
cd "${ROOT}"

[[ -f docker/models/Qwen3-14B-FP8/config.json ]] || { echo "weights missing: bash docker/fetch_model.sh" >&2; exit 1; }

docker build --platform linux/amd64 -f docker/Dockerfile -t "${TAG}" .
docker image inspect -f '{{.Os}}/{{.Architecture}} {{.Size}}' "${TAG}"
docker run --rm --network none --entrypoint "" "${TAG}" \
  bash -c 'cd /code && find . -maxdepth 2 -not -path "./models/*/*" | sort; du -sh /code/models/*'

mkdir -p "${OUT}"
ZIP=gzip
command -v pigz >/dev/null && ZIP="pigz -p 8"
docker save "${TAG}" | ${ZIP} > "${OUT}/${ARCHIVE}"
(cd "${OUT}" && md5sum "${ARCHIVE}" > "${ARCHIVE}.md5")
UNZIP="gzip -dc"
command -v pigz >/dev/null && UNZIP="pigz -dc"
${UNZIP} "${OUT}/${ARCHIVE}" | wc -c > "${OUT}/${ARCHIVE}.tar_bytes"
echo "archive: ${OUT}/${ARCHIVE}"
echo "md5:     $(cat "${OUT}/${ARCHIVE}.md5")"
echo "tar size (bytes, limit 100 GB): $(cat "${OUT}/${ARCHIVE}.tar_bytes")"
