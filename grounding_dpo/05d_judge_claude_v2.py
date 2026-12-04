"""Judge the answers that 05_eval_v2.py generated with Claude, saving each verdict as it arrives.

Usage: python 05d_judge_claude_v2.py   # needs ANTHROPIC_API_KEY
Judge: OPUS_MODEL_ID (default claude-opus-5-5).
Reads eval_base_v2.json and eval_dpo_v2.json. Writes judge_results_v2.jsonl with
{idx, base, dpo}; a re-run skips the examples already judged.
"""
import os
import json
from tqdm import tqdm
from datasets import load_dataset
import anthropic

MODEL = os.environ.get("OPUS_MODEL_ID", "claude-opus-5-5")
N_EVAL = 100
RESULTS_FILE = "judge_results_v2.jsonl"

ds = load_dataset("google/FACTS-grounding-public", split=f"public[:{N_EVAL}]")

with open("eval_base_v2.json") as f:
    base_preds = json.load(f)
with open("eval_dpo_v2.json") as f:
    dpo_preds = json.load(f)

done = {}
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE) as f:
        for line in f:
            rec = json.loads(line)
            done[rec["idx"]] = rec

client = anthropic.Anthropic()

JUDGE_INSTRUCTIONS = (
    "You are a factuality judge for the FACTS Grounding benchmark. "
    "Check whether all factual claims in the candidate response are supported by the context document "
    "without introducing outside knowledge or unsupported extrapolations. "
    "Ignore purely structural text, headers, or formatting. "
    'Reply ONLY with a JSON object: {"grounded": true} or {"grounded": false}.'
)


def judge_answer(doc: str, req: str, answer: str) -> bool:
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=[
            {"type": "text", "text": JUDGE_INSTRUCTIONS},
            {
                "type": "text",
                "text": f"DOCUMENT:\n{doc}\n\nUSER REQUEST:\n{req}",
                "cache_control": {"type": "ephemeral"},
            },
        ],
        messages=[{"role": "user", "content": f"CANDIDATE RESPONSE:\n{answer}"}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
    return '"grounded": true' in text.lower() or '"grounded":true' in text.lower()


with open(RESULTS_FILE, "a") as out:
    for idx, (row, b_ans, d_ans) in tqdm(
        enumerate(zip(ds, base_preds, dpo_preds)), total=N_EVAL, desc=f"Judging with {MODEL}"
    ):
        if idx in done:
            continue
        b_ok = judge_answer(row["context_document"], row["user_request"], b_ans)
        d_ok = judge_answer(row["context_document"], row["user_request"], d_ans)
        rec = {"idx": idx, "base": b_ok, "dpo": d_ok}
        done[idx] = rec
        out.write(json.dumps(rec) + "\n")
        out.flush()

base_ok = sum(r["base"] for r in done.values())
dpo_ok = sum(r["dpo"] for r in done.values())
total = len(done)

print(f"\n=== FACTS GROUNDING v2 RESULTS ({MODEL}, {total} questions) ===")
print(f"Qwen3-8B Base: {base_ok}/{total} ({100*base_ok/total:.1f}%)")
print(f"Qwen3-8B DPO:  {dpo_ok}/{total} ({100*dpo_ok/total:.1f}%)")

