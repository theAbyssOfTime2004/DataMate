#!/usr/bin/env bash
# After vast_agent.sh: run dev again (its first run hit vLLM's 600 s start timeout).
#   setsid nohup bash /workspace/datamate/deploy/vast_agent_dev2.sh > /workspace/out/agent_dev2.log 2>&1 < /dev/null &
set -uo pipefail
OUT=/workspace/out
STATUS="${OUT}/agent_status.txt"
until grep -qE "ALL DONE|FAILED" "${STATUS}" 2>/dev/null; do sleep 30; done
echo "$(date -u +%H:%M:%S) AG_dev2: start" >> "${STATUS}"
(
  export MODEL_DIR=/models/qwen3_14b AGENT_FALLBACK=true AGENT_THINKING=true AGENT_BUDGET_TOKENS=11000
  bash /workspace/datamate/deploy/vast_predict.sh /workspace/train_dev "${OUT}/AG_dev2" > "${OUT}/AG_dev2.stdout" 2>&1
)
n=$(python3 -c "import json,sys; print(sum(1 for l in open(sys.argv[1]) if json.loads(l)['type']!='abstain'))" "${OUT}/AG_dev2/submission.jsonl" 2>/dev/null || echo 0)
echo "$(date -u +%H:%M:%S) AG_dev2: answered ${n}, $(grep -o 'wall_s=[0-9]*' "${OUT}/AG_dev2/predict_stdout.log" 2>/dev/null | tail -1)" >> "${STATUS}"
echo "$(date -u +%H:%M:%S) DEV2 DONE" >> "${STATUS}"
