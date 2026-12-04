"""Judge the answers that 05_eval_opus.py generated, without generating them again.

Usage: python 05b_judge_only.py   # needs ANTHROPIC_API_KEY
Judge: OPUS_MODEL_ID (default claude-opus-5-5).
Reads eval_base.json and eval_dpo.json, and prints the grounded count of each model.
"""
import os
import json
from tqdm import tqdm
from datasets import load_dataset
import anthropic

OPUS_MODEL = os.environ.get("OPUS_MODEL_ID", "claude-opus-5-5")
N_EVAL = 300

ds = load_dataset("google/FACTS-grounding-public", split=f"public[:{N_EVAL}]")

with open("eval_base.json") as f:
    base_preds = json.load(f)
with open("eval_dpo.json") as f:
    dpo_preds = json.load(f)

client = anthropic.Anthropic()

JUDGE_INSTRUCTIONS = (
    "You are a strict factuality judge. Check whether EVERY sentence in the candidate response "
    "is fully supported by the provided document. Do not allow outside knowledge or unsupported extrapolations. "
    "Reply ONLY with a JSON object: {\"grounded\": true} or {\"grounded\": false}."
)

def judge_answer(doc: str, req: str, answer: str) -> bool:
    resp = client.messages.create(
        model=OPUS_MODEL,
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

base_ok, dpo_ok = 0, 0
for row, b_ans, d_ans in tqdm(zip(ds, base_preds, dpo_preds), total=len(ds), desc="Judging with Opus 5.5"):
    if judge_answer(row["context_document"], row["user_request"], b_ans):
        base_ok += 1
    if judge_answer(row["context_document"], row["user_request"], d_ans):
        dpo_ok += 1

print(f"\n=== FACTS GROUNDING RESULTS ({len(ds)} questions) ===")
print(f"Qwen3-8B Base: {base_ok}/{len(ds)} ({100*base_ok/len(ds):.1f}%)")
print(f"Qwen3-8B DPO:  {dpo_ok}/{len(ds)} ({100*dpo_ok/len(ds):.1f}%)")
