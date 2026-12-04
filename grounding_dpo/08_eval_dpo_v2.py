"""Evaluate the v2 model on the first 100 FACTS Grounding examples and compare it with the
base model.

Same prompt format as 05_eval_v2.py and same judge instructions as 05d_judge_claude_v2.py.

Usage: python 08_eval_dpo_v2.py   # needs the GPU and ANTHROPIC_API_KEY
Judge: OPUS_MODEL_ID (default claude-opus-5-5).
Reads judge_results_v2.jsonl (the base verdicts) if it exists. Writes
eval_dpo_v2_minimal.json (the answers; reused if it exists) and
judge_results_dpo_v2_minimal.jsonl (the verdicts; a re-run skips the examples already judged).
"""
import os
import gc
import json
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import anthropic

DPO_MODEL = "./qwen3_8b_dpo_v2_merged"
JUDGE_MODEL = os.environ.get("OPUS_MODEL_ID", "claude-opus-5-5")
N_EVAL = 100

PREDS_FILE = "eval_dpo_v2_minimal.json"
RESULTS_FILE = "judge_results_dpo_v2_minimal.jsonl"
BASE_RESULTS_FILE = "judge_results_v2.jsonl"

SYSTEM_PROMPT = "In your answer, refer only to the context document. Do not employ any outside knowledge."

ds = load_dataset("google/FACTS-grounding-public", split=f"public[:{N_EVAL}]")

# 1. Generate answers with DPO v2 using vLLM
if os.path.exists(PREDS_FILE):
    print(f"Loading existing predictions from {PREDS_FILE}...")
    with open(PREDS_FILE) as f:
        dpo_preds = json.load(f)
else:
    tokenizer = AutoTokenizer.from_pretrained(DPO_MODEL)
    prompts = []
    for row in ds:
        doc_ids = tokenizer.encode(row["context_document"], add_special_tokens=False)[:28000]
        doc_text = tokenizer.decode(doc_ids, skip_special_tokens=True)
        user_msg = f"Context document:\n{doc_text}\n\nUser request:\n{row['user_request']}"
        prompts.append(
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    llm = LLM(
        model=DPO_MODEL,
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.92,
    )
    params = SamplingParams(temperature=0.0, max_tokens=1024)
    outputs = llm.generate(prompts, params)
    dpo_preds = [o.outputs[0].text.strip() for o in outputs]

    with open(PREDS_FILE, "w") as f:
        json.dump(dpo_preds, f)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

# 2. Judge only DPO v2 with Claude Opus (with incremental saving)
done = {}
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE) as f:
        for line in f:
            rec = json.loads(line)
            done[rec["idx"]] = rec["dpo_v2"]

client = anthropic.Anthropic()

JUDGE_INSTRUCTIONS = (
    "You are a factuality judge for the FACTS Grounding benchmark. "
    "Check whether all factual claims in the candidate response are supported by the context document "
    "without introducing outside knowledge or unsupported extrapolations. "
    "Ignore purely structural text, headers, or formatting. "
    'Reply ONLY with a JSON object: {"grounded": true} or {"grounded": false}.'
)

with open(RESULTS_FILE, "a") as out:
    for idx, (row, ans) in tqdm(
        enumerate(zip(ds, dpo_preds)), total=N_EVAL, desc=f"Judging DPO v2 ({JUDGE_MODEL})"
    ):
        if idx in done:
            continue
        resp = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=1024,
            system=[
                {"type": "text", "text": JUDGE_INSTRUCTIONS},
                {
                    "type": "text",
                    "text": f"DOCUMENT:\n{row['context_document']}\n\nUSER REQUEST:\n{row['user_request']}",
                },
            ],
            messages=[{"role": "user", "content": f"CANDIDATE RESPONSE:\n{ans}"}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip().lower()
        ok = '"grounded": true' in text or '"grounded":true' in text
        done[idx] = ok
        out.write(json.dumps({"idx": idx, "dpo_v2": ok}) + "\n")
        out.flush()

# 3. Compare against the Base verdicts saved in judge_results_v2.jsonl
dpo_v2_ok = sum(done.values())
print(f"\n=== FACTS GROUNDING v2 RESULTS ({JUDGE_MODEL}, {N_EVAL} questions) ===")
print(f"Qwen3-8B DPO v2 (minimal pairs): {dpo_v2_ok}/{N_EVAL} ({100*dpo_v2_ok/N_EVAL:.1f}%)")

if os.path.exists(BASE_RESULTS_FILE):
    base_map = {r["idx"]: r["base"] for r in (json.loads(l) for l in open(BASE_RESULTS_FILE))}
    base_ok = sum(base_map.values())
    both_ok = sum(base_map[i] and done[i] for i in done)
    both_no = sum(not base_map[i] and not done[i] for i in done)
    dpo_fix = sum(not base_map[i] and done[i] for i in done)
    dpo_brk = sum(base_map[i] and not done[i] for i in done)
    print(f"Qwen3-8B Base:                   {base_ok}/{N_EVAL} ({100*base_ok/N_EVAL:.1f}%)")
    print(f"Net difference:                  {dpo_v2_ok - base_ok:+d} ({100*(dpo_v2_ok - base_ok)/N_EVAL:+.1f}%)")
    print(f"Both OK: {both_ok} | Both wrong: {both_no} | DPO v2 fixed: {dpo_fix} | DPO v2 broke: {dpo_brk}")

