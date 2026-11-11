#!/usr/bin/env bash
# Unattended E7 measurement on a rented 2 x 5090 box (Qwen3-14B-FP8 only).
#   setsid nohup bash /workspace/datamate/deploy/vast_e7.sh > /workspace/out/e7.log 2>&1 < /dev/null &
# Progress: /workspace/out/e7_status.txt. Results: /workspace/out/<config>_<split>/.
#
# A  baseline, fresh caches                       (dev, val, holdout)
# B  A + EXT_PROMPT_BUDGET_TOKENS=10000           (seeded from A's caches)
# C  A + EXT_FEW_SHOT_SELECT + EXT_THIRD_VOTE_LOG (seeded from A's caches)
# B and C reuse A's answers for every call whose prompt did not change, so the differences
# come only from the changed extension-parser prompts.
set -uo pipefail

W=/workspace
D="${W}/datamate/deploy"
OUT="${W}/out"
STATUS="${OUT}/e7_status.txt"
MODEL=/models/qwen3_14b
mkdir -p "${OUT}"
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "${STATUS}"; }
answered() { python3 -c "import json,sys; print(sum(1 for l in open(sys.argv[1]) if json.loads(l)['type']!='abstain'))" "$1" 2>/dev/null || echo 0; }

say "start"
if ! grep -q "ALL_OK" "${OUT}/fetch_qwen3_14b.log" 2>/dev/null; then
  MANIFEST="${W}/manifests/qwen3_14b" bash "${D}/vast_fetch.sh" Qwen/Qwen3-14B-FP8 "${MODEL}" \
    9a283b4a5efbc09ce247e0ae5b02b744739e525a > "${OUT}/fetch_qwen3_14b.log" 2>&1
fi
grep -q "ALL_OK" "${OUT}/fetch_qwen3_14b.log" || { say "model download FAILED"; exit 1; }
say "model OK"

run() {  # config split [seed_config]
  local config="$1" split="$2" seed="${3:-}"
  local out="${OUT}/${config}_${split}"
  [[ -f "${out}/timing.json" ]] && { say "${config} ${split}: already done"; return; }
  rm -rf "${out}"
  (
    export MODEL_DIR="${MODEL}"
    [[ -n "${seed}" ]] && export SEED_CACHE_FROM="${OUT}/${seed}_${split}"
    case "${config}" in
      A) ;;
      B) export EXT_PROMPT_BUDGET_TOKENS=10000 ;;
      C) export EXT_FEW_SHOT_SELECT=true EXT_THIRD_VOTE_LOG=true ;;
    esac
    bash "${D}/vast_predict.sh" "${W}/train_${split}" "${out}" > "${out}.stdout" 2>&1
  )
  say "${config} ${split}: answered $(answered "${out}/submission.jsonl"), $(grep -o 'wall_s=[0-9]*' "${out}/predict_stdout.log" 2>/dev/null | tail -1)"
}

# The baseline first on every split, then the two variants (dev first: it decides).
for split in dev val holdout; do run A "${split}"; done
for config in B C; do
  for split in dev val holdout; do run "${config}" "${split}" A; done
done
say "ALL DONE"
