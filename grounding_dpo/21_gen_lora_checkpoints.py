"""Generate greedy answers with several LoRA checkpoints of one training run, loading the
base model once. Used to compare checkpoints on the dev prompts before merging one.

Usage:
  python 21_gen_lora_checkpoints.py <prompts.jsonl> <split> <out_dir> <adapter_dir> [<adapter_dir> ...]
  e.g. python 21_gen_lora_checkpoints.py v4/prompts.jsonl dev v4/dev v4/adapter/checkpoint-150 v4/adapter/final

Writes <out_dir>/answers_<adapter name>.jsonl with {id, response, finish_reason}.
Same decoding as the evaluation: single user turn, thinking disabled, greedy, 1,024-token cap.
"""
import json
import os
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

PROMPTS_FILE, SPLIT, OUT_DIR = sys.argv[1:4]
ADAPTERS = sys.argv[4:]
BASE_MODEL = "Qwen/Qwen3-8B"

with open(PROMPTS_FILE) as f:
    rows = [r for r in map(json.loads, f) if r.get("split", SPLIT) == SPLIT]

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
chat = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for row in rows
]

llm = LLM(
    model=BASE_MODEL,
    dtype="bfloat16",
    max_model_len=32768,
    gpu_memory_utilization=0.92,
    enable_lora=True,
    max_lora_rank=32,
)
params = SamplingParams(temperature=0.0, max_tokens=1024)
os.makedirs(OUT_DIR, exist_ok=True)

for n, adapter in enumerate(ADAPTERS, 1):
    name = os.path.basename(adapter.rstrip("/"))
    outputs = llm.generate(chat, params, lora_request=LoRARequest(name, n, adapter))
    out_file = f"{OUT_DIR}/answers_{name}.jsonl"
    with open(out_file, "w") as f:
        for row, out in zip(rows, outputs):
            o = out.outputs[0]
            f.write(json.dumps({"id": row["id"], "response": o.text.strip(), "finish_reason": o.finish_reason}) + "\n")
    print(f"Wrote {len(outputs)} answers to {out_file}", flush=True)
