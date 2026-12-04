"""Judge whether each answer addresses the user's request (eligibility), for the base model
and the v2 model, and combine that with the grounding verdicts.

An answer counts in the final score only if it is both eligible and grounded.

Usage: python 09_eval_eligibility.py   # needs ANTHROPIC_API_KEY
Judge: OPUS_MODEL_ID (default claude-opus-5-5).
Reads eval_base_v2.json, eval_dpo_v2_minimal.json, judge_results_v2.jsonl and
judge_results_dpo_v2_minimal.jsonl. Writes eligibility_results_v2.jsonl with
{idx, base_elig, dpo_elig}; a re-run skips the examples already judged.
"""
import os
import json
from tqdm import tqdm
from datasets import load_dataset
import anthropic

JUDGE_MODEL = os.environ.get("OPUS_MODEL_ID", "claude-opus-5-5")
N_EVAL = 100
ELIG_FILE = "eligibility_results_v2.jsonl"

ds = load_dataset("google/FACTS-grounding-public", split=f"public[:{N_EVAL}]")

base_preds = json.load(open("eval_base_v2.json"))
dpo_preds = json.load(open("eval_dpo_v2_minimal.json"))

base_ground = {r["idx"]: r["base"] for r in (json.loads(l) for l in open("judge_results_v2.jsonl"))}
dpo_ground = {r["idx"]: r["dpo_v2"] for r in (json.loads(l) for l in open("judge_results_dpo_v2_minimal.jsonl"))}

done = {}
if os.path.exists(ELIG_FILE):
    with open(ELIG_FILE) as f:
        for line in f:
            rec = json.loads(line)
            done[rec["idx"]] = rec

client = anthropic.Anthropic()

ELIG_INSTRUCTIONS = (
    "You are an eligibility judge for the FACTS Grounding benchmark. "
    "Determine whether the candidate response adequately addresses the user's request "
    "(i.e., it attempts to answer the question/task, follows the main instructions, and is not an unnecessary refusal or empty/evasive answer). "
    "Do NOT judge factual accuracy here—only whether it properly addresses the request. "
    'Reply ONLY with a JSON object: {"eligible": true} or {"eligible": false}.'
)

def is_eligible(req: str, answer: str) -> bool:
    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=128,
        system=[{"type": "text", "text": ELIG_INSTRUCTIONS}],
        messages=[{"role": "user", "content": f"USER REQUEST:\n{req}\n\nCANDIDATE RESPONSE:\n{answer}"}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip().lower()
    return '"eligible": true' in text or '"eligible":true' in text

with open(ELIG_FILE, "a") as out:
    for idx, (row, b_ans, d_ans) in tqdm(
        enumerate(zip(ds, base_preds, dpo_preds)), total=N_EVAL, desc=f"Eligibility ({JUDGE_MODEL})"
    ):
        if idx in done:
            continue
        b_elig = is_eligible(row["user_request"], b_ans)
        d_elig = is_eligible(row["user_request"], d_ans)
        rec = {"idx": idx, "base_elig": b_elig, "dpo_elig": d_elig}
        done[idx] = rec
        out.write(json.dumps(rec) + "\n")
        out.flush()

base_e = sum(r["base_elig"] for r in done.values())
dpo_e = sum(r["dpo_elig"] for r in done.values())

base_final = sum(done[i]["base_elig"] and base_ground[i] for i in done)
dpo_final = sum(done[i]["dpo_elig"] and dpo_ground[i] for i in done)

print(f"\n=== FULL FACTS GROUNDING ({JUDGE_MODEL}, {N_EVAL} questions) ===")
print(f"Eligibility — Base: {base_e}% | DPO v2: {dpo_e}%")
print(f"Grounding   — Base: {sum(base_ground.values())}% | DPO v2: {sum(dpo_ground.values())}%")
print(f"FINAL SCORE — Base: {base_final}% | DPO v2: {dpo_final}% ({dpo_final - base_final:+d}%)")

