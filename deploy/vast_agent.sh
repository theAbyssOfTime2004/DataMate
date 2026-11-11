#!/usr/bin/env bash
# Unattended agent measurement on a rented 2 x 5090 box (Qwen3-14B-FP8, fresh caches).
#   setsid nohup bash /workspace/datamate/deploy/vast_agent.sh > /workspace/out/agent.log 2>&1 < /dev/null &
# Progress: /workspace/out/agent_status.txt. Results: /workspace/out/<run>/.
#
# Every run has the agent fallback on, with Qwen3 thinking for its steps. The agent only
# answers questions the pipeline abstained on and the trace marks them (agent_from), so one
# run gives both submissions: with the agent, and without it (agent answers -> abstain).
#   dev            tune / check precision of the agent
#   val1, val2     two fresh runs: run-to-run stability (mapping) and the agent on val
#   public         the submission to compare with 0.739
set -uo pipefail

W=/workspace
D="${W}/datamate/deploy"
OUT="${W}/out"
STATUS="${OUT}/agent_status.txt"
MODEL=/models/qwen3_14b
mkdir -p "${OUT}"
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "${STATUS}"; }
answered() { python3 -c "import json,sys; print(sum(1 for l in open(sys.argv[1]) if json.loads(l)['type']!='abstain'))" "$1" 2>/dev/null || echo 0; }
by_agent() { python3 - "$1" <<'PY' 2>/dev/null || echo 0
import glob, json, sys
n = 0
for p in glob.glob(sys.argv[1] + "/logs/*.json"):
    t = json.load(open(p)).get("trace") or {}
    n += bool(t.get("agent_from"))
print(n)
PY
}

say "start"
if ! grep -q "ALL_OK" "${OUT}/fetch_qwen3_14b.log" 2>/dev/null; then
  MANIFEST="${W}/manifests/qwen3_14b" bash "${D}/vast_fetch.sh" Qwen/Qwen3-14B-FP8 "${MODEL}" \
    9a283b4a5efbc09ce247e0ae5b02b744739e525a > "${OUT}/fetch_qwen3_14b.log" 2>&1
fi
grep -q "ALL_OK" "${OUT}/fetch_qwen3_14b.log" || { say "model download FAILED"; exit 1; }
say "model OK"

run() {  # name split_dir
  local name="$1" split="$2"
  local out="${OUT}/${name}"
  [[ -f "${out}/timing.json" ]] && { say "${name}: already done"; return; }
  rm -rf "${out}"
  (
    export MODEL_DIR="${MODEL}"
    export AGENT_FALLBACK=true AGENT_THINKING=true
    # Thinking adds up to 3072 output tokens per step: keep prompt + output inside 16384.
    export AGENT_BUDGET_TOKENS=11000
    bash "${D}/vast_predict.sh" "${split}" "${out}" > "${out}.stdout" 2>&1
  )
  say "${name}: answered $(answered "${out}/submission.jsonl"), by agent $(by_agent "${out}"), $(grep -o 'wall_s=[0-9]*' "${out}/predict_stdout.log" 2>/dev/null | tail -1)"
}

run AG_dev "${W}/train_dev"
run AG_val1 "${W}/train_val"
run AG_val2 "${W}/train_val"
run AG_public "${W}/public_test"
say "ALL DONE"
