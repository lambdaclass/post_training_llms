"""Evaluate the base model and the v1 model on the first 100 FACTS Grounding examples, with
a system prompt and a judge that checks factual claims only.

Same steps as 05_eval_opus.py. The grounding instruction goes in a system prompt, and the
judge ignores headers, formatting and other structural text.

Usage: python 05_eval_v2.py   # needs the GPU and ANTHROPIC_API_KEY
Judge: OPUS_MODEL_ID (default claude-opus-5-5).
Writes eval_base_v2.json and eval_dpo_v2.json (the answers; reused if they exist) and prints
the grounded count of each model.
"""
import os
import gc
import json
import torch
from tqdm import tqdm
from datasets import load_dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import anthropic

BASE_MODEL = "Qwen/Qwen3-8B"
DPO_MODEL = "./qwen3-8b-dpo-merged"
OPUS_MODEL = os.environ.get("OPUS_MODEL_ID", "claude-opus-5-5")
N_EVAL = 100

ds = load_dataset("google/FACTS-grounding-public", split=f"public[:{N_EVAL}]")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

SYSTEM_PROMPT = "In your answer, refer only to the context document. Do not employ any outside knowledge."

def generate_eval(model_path: str, out_file: str):
    if os.path.exists(out_file):
        with open(out_file) as f:
            return json.load(f)

    prompts = []
    for row in ds:
        doc_ids = tokenizer.encode(row["context_document"], add_special_tokens=False)[:30000]
        doc_text = tokenizer.decode(doc_ids, skip_special_tokens=True)
        prompts.append(
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Context document:\n{doc_text}\n\nUser request:\n{row['user_request']}"},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=32768,
        gpu_memory_utilization=0.92,
    )
    params = SamplingParams(temperature=0.0, max_tokens=1024)
    outputs = llm.generate(prompts, params)

    preds = [o.outputs[0].text.strip() for o in outputs]
    with open(out_file, "w") as f:
        json.dump(preds, f)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return preds

base_preds = generate_eval(BASE_MODEL, "eval_base_v2.json")
dpo_preds = generate_eval(DPO_MODEL, "eval_dpo_v2.json")

client = anthropic.Anthropic()

JUDGE_INSTRUCTIONS = (
    "You are a factuality judge for the FACTS Grounding benchmark. "
    "Check whether all factual claims in the candidate response are supported by the context document "
    "without introducing outside knowledge or unsupported extrapolations. "
    "Ignore purely structural text, headers, or formatting. "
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
for row, b_ans, d_ans in tqdm(zip(ds, base_preds, dpo_preds), total=len(ds), desc="Judging v2"):
    if judge_answer(row["context_document"], row["user_request"], b_ans):
        base_ok += 1
    if judge_answer(row["context_document"], row["user_request"], d_ans):
        dpo_ok += 1

print(f"\n=== FACTS GROUNDING v2 RESULTS ({len(ds)} questions) ===")
print(f"Qwen3-8B Base: {base_ok}/{len(ds)} ({100*base_ok/len(ds):.1f}%)")
print(f"Qwen3-8B DPO:  {dpo_ok}/{len(ds)} ({100*dpo_ok/len(ds):.1f}%)")
