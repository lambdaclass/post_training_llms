"""Judge the answers that 05_eval_v2.py generated with a local model (Qwen3-14B, thinking
enabled) instead of Claude.

Usage: python 05c_judge_local.py   # needs the GPU
Reads eval_base_v2.json and eval_dpo_v2.json, and prints the grounded count of each model.
"""
import json
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

JUDGE_MODEL = "Qwen/Qwen3-14B"
N_EVAL = 100

ds = load_dataset("google/FACTS-grounding-public", split=f"public[:{N_EVAL}]")

with open("eval_base_v2.json") as f:
    base_preds = json.load(f)
with open("eval_dpo_v2.json") as f:
    dpo_preds = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL)

JUDGE_INSTRUCTIONS = (
    "You are a factuality judge for the FACTS Grounding benchmark. "
    "Check whether all factual claims in the candidate response are supported by the context document "
    "without introducing outside knowledge or unsupported extrapolations. "
    "Ignore purely structural text, headers, or formatting. "
    'Reply ONLY with a JSON object: {"grounded": true} or {"grounded": false}.'
)


def build_prompt(doc: str, req: str, answer: str) -> str:
    doc_ids = tokenizer.encode(doc, add_special_tokens=False)[:28000]
    doc_text = tokenizer.decode(doc_ids, skip_special_tokens=True)
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": JUDGE_INSTRUCTIONS},
            {
                "role": "user",
                "content": f"DOCUMENT:\n{doc_text}\n\nUSER REQUEST:\n{req}\n\nCANDIDATE RESPONSE:\n{answer}",
            },
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


print("Building evaluation prompts...")
base_prompts = [
    build_prompt(r["context_document"], r["user_request"], a)
    for r, a in zip(ds, base_preds)
]
dpo_prompts = [
    build_prompt(r["context_document"], r["user_request"], a)
    for r, a in zip(ds, dpo_preds)
]

llm = LLM(
    model=JUDGE_MODEL,
    dtype="bfloat16",
    max_model_len=32768,
    gpu_memory_utilization=0.92,
    max_num_seqs=8,
)
params = SamplingParams(temperature=0.0, max_tokens=2048)

print("Judging BASE + DPO in parallel...")
outputs = llm.generate(base_prompts + dpo_prompts, params)


def is_grounded(text: str) -> bool:
    t = text.strip().lower()
    return '"grounded": true' in t or '"grounded":true' in t


base_ok = sum(is_grounded(o.outputs[0].text) for o in outputs[:N_EVAL])
dpo_ok = sum(is_grounded(o.outputs[0].text) for o in outputs[N_EVAL:])

print(f"\n=== FACTS GROUNDING v2 RESULTS — Local Judge ({JUDGE_MODEL}, {N_EVAL} questions) ===")
print(f"Qwen3-8B Base: {base_ok}/{N_EVAL} ({100*base_ok/N_EVAL:.1f}%)")
print(f"Qwen3-8B DPO:  {dpo_ok}/{N_EVAL} ({100*dpo_ok/N_EVAL:.1f}%)")

