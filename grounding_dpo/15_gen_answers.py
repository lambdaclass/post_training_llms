"""Generate one answer per prompt for any prompts file (same decoding as the FACTS evaluation).

Each prompt is a single user turn. Qwen3 thinking disabled, greedy, 1,024-token cap.

Usage:
  python 15_gen_answers.py <model_path_or_hf_id> <prompts.jsonl> <out.jsonl>
  e.g. python 15_gen_answers.py Qwen/Qwen3-8B v3/prompts.jsonl v3/answers_base.jsonl

The prompts file needs `id` and `prompt` fields. Writes {id, response, finish_reason, completion_tokens}.
"""
import json
import os
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL, PROMPTS_FILE, OUT_FILE = sys.argv[1:4]
MAX_NEW_TOKENS = 1024
MAX_MODEL_LEN = 32768

if os.path.exists(OUT_FILE):
    sys.exit(f"{OUT_FILE} already exists; delete it to regenerate.")

with open(PROMPTS_FILE) as f:
    rows = [json.loads(line) for line in f]

tokenizer = AutoTokenizer.from_pretrained(MODEL)
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for row in rows
]
too_long = [
    row["id"]
    for row, p in zip(rows, prompts)
    if len(tokenizer.encode(p, add_special_tokens=False)) + MAX_NEW_TOKENS > MAX_MODEL_LEN
]
if too_long:
    sys.exit(f"{len(too_long)} prompts do not fit in {MAX_MODEL_LEN} tokens: {too_long[:10]}")

llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92)
outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS))

with open(OUT_FILE + ".tmp", "w") as f:
    for row, out in zip(rows, outputs):
        o = out.outputs[0]
        rec = {
            "id": row["id"],
            "response": o.text.strip(),
            "finish_reason": o.finish_reason,
            "completion_tokens": len(o.token_ids),
        }
        f.write(json.dumps(rec) + "\n")
os.replace(OUT_FILE + ".tmp", OUT_FILE)
print(f"Wrote {len(outputs)} answers to {OUT_FILE}")
