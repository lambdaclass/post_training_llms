"""Generate answers for the full FACTS Grounding public set (860 examples).

Same protocol as grounding_dpo/10_gen_facts_full.py, chosen to match Latent's
post-training benchmark write-up:
  - the prompt is the dataset's own `full_prompt` (instruction + document + request),
    sent as a single user turn with no extra system prompt
  - no thinking, greedy decoding, 1,024-token cap

"No thinking" needs care with Inkling 2: the lowest reasoning effort still produces a
thinking message, so the prompt opens the answer message itself (common.render_prompt).
The 1,024 tokens are therefore all answer tokens, as they are for Qwen3.

Runs in the vLLM environment.
Usage:
  python 07_gen_facts.py <name> <model_path_or_hf_id>
  e.g. python 07_gen_facts.py base unsloth/Inkling-2-Mini
       python 07_gen_facts.py dpo_v2 models/inkling2mini_dpo_v2

Writes facts_full/preds_<name>.jsonl, one line per example in dataset order.
Run it once per model: each run needs the whole GPU.
"""
import json
import os
import sys

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common import clean_answer, has_stray_special_tokens, render_prompt

NAME, MODEL = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
OUT_DIR = "facts_full"
OUT_FILE = f"{OUT_DIR}/preds_{NAME}.jsonl"
MAX_NEW_TOKENS = 1024
# The longest FACTS prompt is 32,622 tokens with the Inkling tokenizer, so 32,768 (the
# value used for Qwen3) leaves no room for its answer.
MAX_MODEL_LEN = 40960

if os.path.exists(OUT_FILE):
    sys.exit(f"{OUT_FILE} already exists; delete it to regenerate.")
os.makedirs(OUT_DIR, exist_ok=True)

ds = load_dataset("google/FACTS-grounding-public", split="public")
if LIMIT:
    ds = ds.select(range(LIMIT))
tokenizer = AutoTokenizer.from_pretrained(MODEL)

prompts = [render_prompt(tokenizer, [{"role": "user", "content": row["full_prompt"]}]) for row in ds]

# Never truncate a document silently: stop if any prompt does not fit the context.
too_long = [
    i
    for i, p in enumerate(prompts)
    if len(tokenizer.encode(p, add_special_tokens=False)) + MAX_NEW_TOKENS > MAX_MODEL_LEN
]
if too_long:
    sys.exit(f"{len(too_long)} prompts do not fit in {MAX_MODEL_LEN} tokens: {too_long[:10]}")

llm = LLM(model=MODEL, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90)
outputs = llm.generate(
    prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, skip_special_tokens=False)
)

tmp_file = OUT_FILE + ".tmp"
with open(tmp_file, "w") as f:
    for idx, out in enumerate(outputs):
        o = out.outputs[0]
        rec = {
            "idx": idx,
            "response": clean_answer(o.text),
            "finish_reason": o.finish_reason,
            "completion_tokens": len(o.token_ids),
            "stray_special_tokens": has_stray_special_tokens(o.text),
        }
        f.write(json.dumps(rec) + "\n")
os.replace(tmp_file, OUT_FILE)

capped = sum(out.outputs[0].finish_reason == "length" for out in outputs)
stray = sum(has_stray_special_tokens(out.outputs[0].text) for out in outputs)
print(f"Wrote {len(outputs)} answers to {OUT_FILE}")
print(f"{capped} hit the {MAX_NEW_TOKENS}-token cap; {stray} contain special tokens")
