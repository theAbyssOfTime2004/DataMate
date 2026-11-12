#!/usr/bin/env bash
# After vast_bench.sh: one public run with the new-term gate on, the agent as in the
# 2026-11-12 submission (strategies 0,1, no brief / views). The trace keeps the pipeline's
# answer of every gated question (new_term_held), so this one run gives both submissions.
#   setsid nohup bash /workspace/datamate_gate/deploy/vast_gate.sh > /workspace/out/gate.log 2>&1 < /dev/null &
set -uo pipefail
OUT=/workspace/out
STATUS="${OUT}/bench_status.txt"
until grep -qE "ALL DONE|FAILED" "${STATUS}" 2>/dev/null; do sleep 30; done
echo "$(date -u +%H:%M:%S) G_public: start" >> "${STATUS}"
(
  export REPO=/workspace/datamate_gate MODEL_DIR=/models/qwen3_14b
  export AGENT_FALLBACK=true AGENT_THINKING=true AGENT_BUDGET_TOKENS=11000 NEW_TERM_GATE=true
  bash /workspace/datamate_gate/deploy/vast_predict.sh /workspace/public_test "${OUT}/G_public" > "${OUT}/G_public.stdout" 2>&1
)
n=$(python3 -c "import json,sys; print(sum(1 for l in open(sys.argv[1]) if json.loads(l)['type']!='abstain'))" "${OUT}/G_public/submission.jsonl" 2>/dev/null || echo 0)
echo "$(date -u +%H:%M:%S) G_public: answered ${n}, $(grep -o 'wall_s=[0-9]*' "${OUT}/G_public/predict_stdout.log" 2>/dev/null | tail -1)" >> "${STATUS}"
echo "$(date -u +%H:%M:%S) GATE DONE" >> "${STATUS}"
