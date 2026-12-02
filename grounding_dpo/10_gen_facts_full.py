"""Generate answers for the full FACTS Grounding public set (860 examples).

Protocol, chosen to match Latent's post-training benchmark write-up:
  - the prompt is the dataset's own `full_prompt` (instruction + document + request),
    sent as a single user turn with no extra system prompt
  - Qwen3 thinking disabled, greedy decoding, 1,024-token cap

Usage:
  python 10_gen_facts_full.py <name> <model_path_or_hf_id>
  e.g. python 10_gen_facts_full.py base Qwen/Qwen3-8B

  python 10_gen_facts_full.py --lora <base_model> <name>=<adapter_dir> [<name>=<adapter_dir> ...]
  e.g. python 10_gen_facts_full.py --lora Qwen/Qwen3-8B dpo_v4_step150=v4/adapter/checkpoint-150
  (several LoRA checkpoints of one run, loading the base model once)

Writes facts_full/preds_<name>.jsonl, one line per example in dataset order.
Run it once per model: each run needs the whole GPU.
"""
import json
import os
import sys

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

LORA = sys.argv[1] == "--lora"
MODEL = sys.argv[2]
# (name, adapter directory or None for the model itself)
RUNS = [tuple(arg.split("=", 1)) for arg in sys.argv[3:]] if LORA else [(sys.argv[1], None)]
OUT_DIR = "facts_full"
MAX_NEW_TOKENS = 1024
MAX_MODEL_LEN = 32768

for name, _ in RUNS:
    if os.path.exists(f"{OUT_DIR}/preds_{name}.jsonl"):
        sys.exit(f"{OUT_DIR}/preds_{name}.jsonl already exists; delete it to regenerate.")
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
    **({"enable_lora": True, "max_lora_rank": 32} if LORA else {}),
)
params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)

for n, (name, adapter) in enumerate(RUNS, 1):
    outputs = llm.generate(prompts, params, lora_request=LoRARequest(name, n, adapter) if adapter else None)
    out_file = f"{OUT_DIR}/preds_{name}.jsonl"
    with open(out_file + ".tmp", "w") as f:
        for idx, out in enumerate(outputs):
            o = out.outputs[0]
            rec = {
                "idx": idx,
                "response": o.text.strip(),
                "finish_reason": o.finish_reason,
                "completion_tokens": len(o.token_ids),
            }
            f.write(json.dumps(rec) + "\n")
    os.replace(out_file + ".tmp", out_file)
    capped = sum(out.outputs[0].finish_reason == "length" for out in outputs)
    print(f"Wrote {len(outputs)} answers to {out_file} ({capped} hit the {MAX_NEW_TOKENS}-token cap)", flush=True)
