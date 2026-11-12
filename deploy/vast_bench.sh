#!/usr/bin/env bash
# Agent bench on a rented 2 x 5090 box (Qwen3-14B-FP8). Every bench question goes
# straight to the agent (AGENT_ONLY), so its answers can be scored on train answers:
#   setsid nohup bash /workspace/datamate/deploy/vast_bench.sh > /workspace/out/bench.log 2>&1 < /dev/null &
# Progress: /workspace/out/bench_status.txt. Results: /workspace/out/<run>/.
#
#   B0  strategies 0,1                    (the setup in the 2026-11-12 submission)
#   B1  strategies 0,1,2                  (idea 1: a third way of working, 2 of 3 votes)
#   B2  strategies 0,1,2 + brief          (ideas 1 + 2)
#   B4  strategies 0,1,2 + brief + views  (ideas 1 + 2 + 3)
#   B5  strategies 0,1,2 + views          (ideas 1 + 3)
# Each run starts from the previous run's caches: same mappings, and prompts that did not
# change are not sent again. Then dev and val in full with B4 (pipeline + agent fallback).
set -uo pipefail

W=/workspace
D="${W}/datamate/deploy"
OUT="${W}/out"
STATUS="${OUT}/bench_status.txt"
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

run() {  # name split_dir seed_run agent_only strategies brief views
  local name="$1" split="$2" seed="$3" only="$4" strategies="$5" brief="$6" views="$7"
  local out="${OUT}/${name}"
  [[ -f "${out}/timing.json" ]] && { say "${name}: already done"; return; }
  rm -rf "${out}"
  (
    export MODEL_DIR="${MODEL}"
    export AGENT_FALLBACK=true AGENT_THINKING=true AGENT_BUDGET_TOKENS=11000
    export AGENT_ONLY="${only}" AGENT_STRATEGIES="${strategies}" AGENT_BRIEF="${brief}" AGENT_VIEWS="${views}"
    if [[ -n "${seed}" && -d "${OUT}/${seed}/work/cache" ]]; then export SEED_CACHE_FROM="${OUT}/${seed}"; fi
    bash "${D}/vast_predict.sh" "${split}" "${out}" > "${out}.stdout" 2>&1
  )
  say "${name}: answered $(answered "${out}/submission.jsonl"), $(grep -o 'wall_s=[0-9]*' "${out}/predict_stdout.log" 2>/dev/null | tail -1)"
}

run B0 "${W}/train_bench" "" true "[0,1]" false false
run B1 "${W}/train_bench" B0 true "[0,1,2]" false false
run B2 "${W}/train_bench" B1 true "[0,1,2]" true false
run B4 "${W}/train_bench" B2 true "[0,1,2]" true true
run B5 "${W}/train_bench" B4 true "[0,1,2]" false true
say "BENCH DONE"
run F_dev "${W}/train_dev" "" false "[0,1,2]" true true
run F_val "${W}/train_val" "" false "[0,1,2]" true true
say "ALL DONE"
