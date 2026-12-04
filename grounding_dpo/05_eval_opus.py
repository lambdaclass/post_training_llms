"""Evaluate the base model and the v1 model on the first N_EVAL FACTS Grounding examples.

Generates one greedy answer per example with each model (document cut to 30,000 tokens,
thinking disabled, 1,024-token cap), then asks a Claude judge whether every sentence of the
answer is supported by the document.

Usage: python 05_eval_opus.py   # needs the GPU and ANTHROPIC_API_KEY
Judge: OPUS_MODEL_ID (default claude-opus-5-5).
Writes eval_base.json and eval_dpo.json (the answers; reused if they exist) and prints the
grounded count of each model.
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
N_EVAL = 300  # Change to 860 for the full public set

ds = load_dataset("google/FACTS-grounding-public", split=f"public[:{N_EVAL}]")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

def generate_eval(model_path: str, out_file: str):
    if os.path.exists(out_file):
        print(f"Loading existing answers from {out_file}...")
        with open(out_file) as f:
            return json.load(f)

    prompts = []
    for row in ds:
        # Truncate only the document to 30,000 tokens so the Request is never cut off
        doc_ids = tokenizer.encode(row["context_document"], add_special_tokens=False)[:30000]
        doc_text = tokenizer.decode(doc_ids, skip_special_tokens=True)
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Document:\n{doc_text}\n\nRequest:\n{row['user_request']}"}],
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

print("Getting answers from the BASE model...")
base_preds = generate_eval(BASE_MODEL, "eval_base.json")

print("Getting answers from the DPO model...")
dpo_preds = generate_eval(DPO_MODEL, "eval_dpo.json")

client = anthropic.Anthropic()

JUDGE_INSTRUCTIONS = (
    "You are a strict factuality judge. Check whether EVERY sentence in the candidate response "
    "is fully supported by the provided document. Do not allow outside knowledge or unsupported extrapolations. "
    "Reply ONLY with a JSON object: {\"grounded\": true} or {\"grounded\": false}."
)

def judge_answer(doc: str, req: str, answer: str) -> bool:
    resp = client.messages.create(
        model=OPUS_MODEL,
        max_tokens=64,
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
    text = resp.content[0].text.strip()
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

