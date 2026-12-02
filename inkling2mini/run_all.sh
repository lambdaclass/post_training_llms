#!/usr/bin/env bash
# Run the whole pipeline unattended on one GPU.
#
#   ./run_all.sh            progress in logs/status.log, one log per step in logs/
#
# GPU steps run one at a time. The steps that only call Claude (the v2 editor and the
# FACTS judge) run in the background meanwhile. The minimal-edit variant (v2) is trained
# before the probe-guided one (v1), because it is the one that worked on Qwen3-8B.
#
# Needs ANTHROPIC_API_KEY in the environment or in $ENV_FILE (default /workspace/.env).
# A step whose output already exists is skipped, so the script can be re-run after a failure.
set -u
cd "$(dirname "$0")"

VENV_ROOT="${VENV_ROOT:-/workspace/venvs}"
ENV_FILE="${ENV_FILE:-/workspace/.env}"
T="$VENV_ROOT/train/bin/python"
V="$VENV_ROOT/vllm/bin/python"
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY or put it in $ENV_FILE}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
BASE="${INKLING_BASE_MODEL:-unsloth/Inkling-2-Mini}"
JUDGE="${JUDGE_MODEL_ID:-claude-opus-5}"

mkdir -p logs
STATUS=logs/status.log
rm -f logs/v2_pairs.ready
stamp() { date -u '+%F %H:%M'; }

run() { # run <step> <command...>
  local name=$1; shift
  echo "$(stamp) START $name" >> "$STATUS"
  "$@" > "logs/$name.log" 2>&1
  local rc=$?
  echo "$(stamp) END   $name rc=$rc" >> "$STATUS"
  return $rc
}

step() { # step <output file> <step> <command...>: skip if the output is already there
  local output=$1; shift
  if [ -e "$output" ]; then
    echo "$(stamp) SKIP  $1 ($output exists)" >> "$STATUS"
    return 0
  fi
  run "$@"
}

train_and_eval() { # DPO, merge and FACTS answers on the GPU; the judge in the background
  local v=$1 model="models/inkling2mini_dpo_$1"
  step "adapters/dpo_$v/adapter_model.safetensors" "05_train_$v" "$T" 05_train_dpo.py "$v" || return 1
  step "$model/config.json" "06_merge_$v" "$T" 06_merge_lora.py "adapters/dpo_$v" "$model" || return 1
  step "facts_full/preds_dpo_$v.jsonl" "07_facts_$v" "$V" 07_gen_facts.py "dpo_$v" "$model" || return 1
  (run "08_judge_$v" "$V" 08_judge_facts.py "dpo_$v") &
}

echo "$(stamp) ---- run_all.sh started" >> "$STATUS"

# v2: base answers on the GPU, then the Claude edits in the background.
# The second pass retries the documents whose call failed in the first.
if step dpo_v2_rollouts.json 04_rollouts "$V" 04_gen_minimal_pairs.py --rollouts-only; then
  (
    run 04_edits "$V" 04_gen_minimal_pairs.py
    run 04_edits_retry "$V" 04_gen_minimal_pairs.py
    touch logs/v2_pairs.ready
  ) &
else
  touch logs/v2_pairs.ready # nothing to wait for; 05 will report the missing pairs
fi

# Base model on FACTS. A 12-call pilot checks the judge and estimates its cost before the batch.
if step facts_full/preds_base.jsonl 07_facts_base "$V" 07_gen_facts.py base "$BASE"; then
  (
    step "facts_full/judge_base__${JUDGE}.jsonl" 08_pilot_base "$V" 08_judge_facts.py base --pilot 12
    run 08_judge_base "$V" 08_judge_facts.py base
  ) &
fi

# The probe: AUROC per layer visit, and the scorer for v1.
step probe.joblib 01_probe "$T" 01_train_probe.py

# v2 training as soon as its pairs are ready.
until [ -f logs/v2_pairs.ready ]; do sleep 60; done
train_and_eval v2

# v1: rollouts, probe-scored pairs, training.
step rollouts.jsonl 02_generate "$V" 02_generate.py
if [ -f probe.joblib ] && [ -f rollouts.jsonl ]; then
  step dpo_pairs.jsonl 03_score_pairs "$T" 03_score_pairs.py
fi
train_and_eval v1

wait # the judge batches

names="base"
for v in v1 v2; do
  if [ -f "facts_full/judge_dpo_${v}__${JUDGE}.jsonl" ]; then names="$names dpo_$v"; fi
done
if [ -f "facts_full/judge_base__${JUDGE}.jsonl" ]; then
  # shellcheck disable=SC2086
  run 09_report "$V" 09_facts_report.py $names
fi
echo "$(stamp) ALL DONE" >> "$STATUS"
