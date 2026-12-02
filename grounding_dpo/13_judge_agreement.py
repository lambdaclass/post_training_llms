"""Check how well a cheaper judge reproduces the reference judge's verdicts.

The v3 pipeline needs thousands of sentence-level judgments to build training pairs.
Before using a cheaper model for that, this script judges answers that the reference
judge (claude-opus-5) already judged in facts_full/, with the same prompt, and reports
the agreement and the cost.

Usage:
  python 13_judge_agreement.py <candidate_model> [answers_per_model]
  e.g. python 13_judge_agreement.py claude-haiku-5-5 75

Writes facts_full/agreement_<candidate_model>.jsonl (re-runs reuse what is there).
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic
from datasets import load_dataset

from facts_judge import BAD_LABELS, build_judge_prompt, call_direct, cost_usd, judge_template, message_text, parse_sentences, verdict

CANDIDATE = sys.argv[1]
N_PER_MODEL = int(sys.argv[2]) if len(sys.argv) > 2 else 75
REFERENCE = "claude-opus-5"
MODELS = ["base", "dpo_v2"]
OUT_FILE = f"facts_full/agreement_{CANDIDATE}.jsonl"

ds = load_dataset("google/FACTS-grounding-public", split="public")
template = judge_template()
client = anthropic.Anthropic(max_retries=6)


def load(path):
    with open(path) as f:
        return {r["idx"]: r for r in map(json.loads, f)}


preds = {m: load(f"facts_full/preds_{m}.jsonl") for m in MODELS}
reference = {m: load(f"facts_full/judge_{m}__{REFERENCE}.jsonl") for m in MODELS}

rng = random.Random(0)
sample = [(m, idx) for m in MODELS for idx in rng.sample(range(len(ds)), N_PER_MODEL)]

done = {}
if os.path.exists(OUT_FILE):
    with open(OUT_FILE) as f:
        done = {(r["model"], r["idx"]): r for r in map(json.loads, f)}


def judge_one(item):
    m, idx = item
    row = ds[idx]
    prompt = build_judge_prompt(template, row["user_request"], row["context_document"], preds[m][idx]["response"])
    msg = call_direct(client, CANDIDATE, prompt)
    labels = [s["label"] for s in parse_sentences(message_text(msg))]
    return {
        "model": m,
        "idx": idx,
        "grounded": verdict(labels, msg.stop_reason),
        "labels": labels,
        "stop_reason": msg.stop_reason,
        "input_tokens": msg.usage.input_tokens,
        "output_tokens": msg.usage.output_tokens,
    }


todo = [item for item in sample if item not in done]
with ThreadPoolExecutor(max_workers=8) as pool, open(OUT_FILE, "a") as out:
    for rec in pool.map(judge_one, todo):
        done[(rec["model"], rec["idx"])] = rec
        out.write(json.dumps(rec) + "\n")
        out.flush()

pairs = [(reference[m][idx]["grounded"], done[(m, idx)]["grounded"], m, idx) for m, idx in sample]
usable = [(r, c) for r, c, _, _ in pairs if r is not None and c is not None]
n = len(usable)
agree = sum(r == c for r, c in usable)
tp = sum(r is False and c is False for r, c in usable)  # both say "not grounded"
fp = sum(r is True and c is False for r, c in usable)
fn = sum(r is False and c is True for r, c in usable)
tn = sum(r is True and c is True for r, c in usable)
p_ref, p_cand = (tp + fn) / n, (tp + fp) / n
p_chance = p_ref * p_cand + (1 - p_ref) * (1 - p_cand)
kappa = (agree / n - p_chance) / (1 - p_chance)

print(f"\n=== {CANDIDATE} vs {REFERENCE} on {len(sample)} answers ===")
print(f"no verdict from candidate: {sum(c is None for _, c, _, _ in pairs)}")
print(f"agreement: {agree}/{n} ({100 * agree / n:.1f}%) | Cohen's kappa {kappa:.2f}")
print(f"reference says not grounded: {tp + fn} | candidate catches {tp} ({100 * tp / max(tp + fn, 1):.0f}%)")
print(f"reference says grounded:     {tn + fp} | candidate agrees on {tn} ({100 * tn / max(tn + fp, 1):.0f}%)")
print(f"grounded rate: reference {100 * (1 - p_ref):.1f}% | candidate {100 * (1 - p_cand):.1f}%")
for m in MODELS:
    sub = [(r, c) for r, c, mm, _ in pairs if mm == m and r is not None and c is not None]
    print(f"  {m}: reference {100 * sum(r for r, _ in sub) / len(sub):.0f}% grounded, candidate {100 * sum(c for _, c in sub) / len(sub):.0f}%")
bad_ref = sum(sum(l in BAD_LABELS for l in reference[m][idx]["labels"]) for m, idx in sample)
bad_cand = sum(sum(l in BAD_LABELS for l in done[(m, idx)]["labels"]) for m, idx in sample)
print(f"bad sentences flagged: reference {bad_ref} | candidate {bad_cand}")

tokens_in = sum(done[item]["input_tokens"] for item in sample)
tokens_out = sum(done[item]["output_tokens"] for item in sample)
per_1000 = 1000 / len(sample)
print(f"tokens per answer: {tokens_in / len(sample):.0f} in, {tokens_out / len(sample):.0f} out")
print(f"cost per 1,000 answers: ${cost_usd(CANDIDATE, tokens_in * per_1000, tokens_out * per_1000, True):.2f} batch, ${cost_usd(CANDIDATE, tokens_in * per_1000, tokens_out * per_1000, False):.2f} direct")
