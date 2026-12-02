"""Generate several attempts per prompt: the greedy answer plus samples at temperature 0.7.

This is the "answer each prompt several times" step of Latent's recipe. Train prompts get
the greedy answer and N samples; dev prompts only get the greedy answer.

Usage:
  python 19_gen_samples.py <model_path_or_hf_id> <prompts.jsonl> <out.jsonl> [n_samples]
  e.g. python 19_gen_samples.py Qwen/Qwen3-8B v4/prompts.jsonl v4/attempts_base.jsonl 4

Writes {id, attempts: [{kind: "greedy" | "sample", response, finish_reason}]}; the greedy
attempt is always first.
"""
import json
import os
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL, PROMPTS_FILE, OUT_FILE = sys.argv[1:4]
N_SAMPLES = int(sys.argv[4]) if len(sys.argv) > 4 else 4
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 1024
MAX_MODEL_LEN = 32768

if os.path.exists(OUT_FILE):
    sys.exit(f"{OUT_FILE} already exists; delete it to regenerate.")

with open(PROMPTS_FILE) as f:
    rows = [json.loads(line) for line in f]

tokenizer = AutoTokenizer.from_pretrained(MODEL)
chat = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for row in rows
]

llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92)
greedy = llm.generate(chat, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS))
train = [k for k, row in enumerate(rows) if row.get("split", "train") == "train"]
sampled = llm.generate(
    [chat[k] for k in train],
    SamplingParams(n=N_SAMPLES, temperature=TEMPERATURE, max_tokens=MAX_NEW_TOKENS, seed=0),
)
samples_of = dict(zip(train, sampled))

with open(OUT_FILE + ".tmp", "w") as f:
    for k, row in enumerate(rows):
        g = greedy[k].outputs[0]
        attempts = [{"kind": "greedy", "response": g.text.strip(), "finish_reason": g.finish_reason}]
        if k in samples_of:
            attempts += [
                {"kind": "sample", "response": o.text.strip(), "finish_reason": o.finish_reason}
                for o in samples_of[k].outputs
            ]
        f.write(json.dumps({"id": row["id"], "attempts": attempts}) + "\n")
os.replace(OUT_FILE + ".tmp", OUT_FILE)
print(f"Wrote attempts for {len(rows)} prompts to {OUT_FILE} ({len(train)} with {N_SAMPLES} samples)")
