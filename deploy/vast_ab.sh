#!/usr/bin/env bash
# Unattended model comparison on a rented 2 x 5090 box (runs while the laptop is off).
#   nohup bash /workspace/datamate/deploy/vast_ab.sh > /workspace/out/ab.log 2>&1 &
# Progress: /workspace/out/ab_status.txt. Results: /workspace/out/<model>_<split>/.
# Each model: download (sha256-checked), a 20-question smoke run, then train val + holdout.
# A model whose smoke run fails (vLLM does not start, or almost nothing answered) is skipped.
set -uo pipefail

W=/workspace
D="${W}/datamate/deploy"
OUT="${W}/out"
STATUS="${OUT}/ab_status.txt"
mkdir -p "${OUT}"
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "${STATUS}"; }

# name | hf repo | revision | served name | reasoning parser | extra vLLM args
MODELS=(
  "qwen35_9b|Qwen/Qwen3.5-9B|c202236235762e1c871ad0ccb60c8ee5ba337b9a|qwen3.5-9b|qwen3|--limit-mm-per-prompt {\"image\":0,\"video\":0}"
  "gemma4_12b|google/gemma-4-12B-it|43c9d014b231474fa7212dbb48a762566c2b255d|gemma-4-12b|-|--limit-mm-per-prompt {\"image\":0,\"video\":0}"
  "qwen3_14b|Qwen/Qwen3-14B-FP8|9a283b4a5efbc09ce247e0ae5b02b744739e525a|qwen3-14b|qwen3|"
)

say "start"
# Smoke split: 20 questions of train val, sharing its data.
python3 - <<'PY'
import json, os, shutil
src, dst = "/workspace/train_val", "/workspace/train_smoke"
shutil.rmtree(dst, ignore_errors=True)
os.makedirs(dst)
for name in ("rulebook.md", "calendar.csv"):
    shutil.copy(os.path.join(src, name), dst)
os.symlink(os.path.join(src, "data"), os.path.join(dst, "data"))
lines = [l for l in open(os.path.join(src, "questions.jsonl"), encoding="utf-8") if l.strip()]
step = max(1, len(lines) // 20)
open(os.path.join(dst, "questions.jsonl"), "w", encoding="utf-8").writelines(lines[::step][:20])
PY

# Downloads in parallel.
pids=()
for entry in "${MODELS[@]}"; do
  IFS='|' read -r name repo rev served parser extra <<< "${entry}"
  MANIFEST="${W}/manifests/${name}" bash "${D}/vast_fetch.sh" "${repo}" "/models/${name}" "${rev}"     > "${OUT}/fetch_${name}.log" 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  IFS='|' read -r name _ <<< "${MODELS[$i]}"
  if wait "${pids[$i]}"; then say "fetch ${name} OK"; else say "fetch ${name} FAILED (see fetch_${name}.log)"; fi
done

run() {  # name served parser extra split_dir out_dir
  local name="$1" served="$2" parser="$3" extra="$4" split="$5" out="$6"
  [[ "${parser}" == "-" ]] && parser=""
  MODEL_DIR="/models/${name}" LLM_MODEL="${served}" DATAMATE_REASONING_PARSER="${parser}" \
    DATAMATE_VLLM_EXTRA_ARGS="${extra}" bash "${D}/vast_predict.sh" "${split}" "${out}" \
    > "${out}.stdout" 2>&1
}

answered() { python3 -c "import json,sys; print(sum(1 for l in open(sys.argv[1]) if json.loads(l)['type']!='abstain'))" "$1" 2>/dev/null || echo 0; }

for entry in "${MODELS[@]}"; do
  IFS='|' read -r name repo rev served parser extra <<< "${entry}"
  grep -q "ALL_OK" "${OUT}/fetch_${name}.log" || { say "${name}: skipped (download failed)"; continue; }
  if [[ "${name}" != "qwen3_14b" ]]; then
    run "${name}" "${served}" "${parser}" "${extra}" "${W}/train_smoke" "${OUT}/${name}_smoke"
    n="$(answered "${OUT}/${name}_smoke/submission.jsonl")"
    if [[ "${n}" -lt 5 && -n "${extra}" ]]; then
      say "${name}: smoke answered ${n}/20 with extra args; retry without them"
      run "${name}" "${served}" "${parser}" "" "${W}/train_smoke" "${OUT}/${name}_smoke2"
      n="$(answered "${OUT}/${name}_smoke2/submission.jsonl")"
      extra=""
    fi
    say "${name}: smoke answered ${n}/20"
    [[ "${n}" -ge 5 ]] || { say "${name}: skipped (smoke failed)"; continue; }
    run "${name}" "${served}" "${parser}" "${extra}" "${W}/train_val" "${OUT}/${name}_val"
    say "${name}: val done, answered $(answered "${OUT}/${name}_val/submission.jsonl")/631, $(grep -o 'wall_s=[0-9]*' "${OUT}/${name}_val/predict_stdout.log" | tail -1)"
  fi
  run "${name}" "${served}" "${parser}" "${extra}" "${W}/train_holdout" "${OUT}/${name}_holdout"
  say "${name}: holdout done, answered $(answered "${OUT}/${name}_holdout/submission.jsonl")/120"
done
say "ALL DONE"
