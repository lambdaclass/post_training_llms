"""Generate answers for the full FACTS Grounding public set (860 examples).

Protocol, chosen to match Latent's post-training benchmark write-up:
  - the prompt is the dataset's own `full_prompt` (instruction + document + request),
    sent as a single user turn with no extra system prompt
  - Qwen3 thinking disabled, greedy decoding, 1,024-token cap

Usage:
  python 10_gen_facts_full.py <name> <model_path_or_hf_id>
  e.g. python 10_gen_facts_full.py base Qwen/Qwen3-8B

Writes facts_full/preds_<name>.jsonl, one line per example in dataset order.
Run it once per model: each run needs the whole GPU.
"""
import json
import os
import sys

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

NAME, MODEL = sys.argv[1], sys.argv[2]
OUT_DIR = "facts_full"
OUT_FILE = f"{OUT_DIR}/preds_{NAME}.jsonl"
MAX_NEW_TOKENS = 1024
MAX_MODEL_LEN = 32768

if os.path.exists(OUT_FILE):
    sys.exit(f"{OUT_FILE} already exists; delete it to regenerate.")
os.makedirs(OUT_DIR, exist_ok=True)

ds = load_dataset("google/FACTS-grounding-public", split="public")
tokenizer = AutoTokenizer.from_pretrained(MODEL)

prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": row["full_prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for row in ds
]

# Never truncate a document silently: stop if any prompt does not fit the context.
too_long = [
    i
    for i, p in enumerate(prompts)
    if len(tokenizer.encode(p, add_special_tokens=False)) + MAX_NEW_TOKENS > MAX_MODEL_LEN
]
if too_long:
    sys.exit(f"{len(too_long)} prompts do not fit in {MAX_MODEL_LEN} tokens: {too_long[:10]}")

llm = LLM(
    model=MODEL,
    dtype="bfloat16",
    max_model_len=MAX_MODEL_LEN,
    gpu_memory_utilization=0.92,
)
outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS))

tmp_file = OUT_FILE + ".tmp"
with open(tmp_file, "w") as f:
    for idx, out in enumerate(outputs):
        o = out.outputs[0]
        rec = {
            "idx": idx,
            "response": o.text.strip(),
            "finish_reason": o.finish_reason,
            "completion_tokens": len(o.token_ids),
        }
        f.write(json.dumps(rec) + "\n")
os.replace(tmp_file, OUT_FILE)

capped = sum(out.outputs[0].finish_reason == "length" for out in outputs)
print(f"Wrote {len(outputs)} answers to {OUT_FILE} ({capped} hit the {MAX_NEW_TOKENS}-token cap)")
