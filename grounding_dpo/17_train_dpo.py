"""Train Qwen3-8B with DPO on a pairs file (used for v3 and v4).

Same LoRA setup as v2 (07_train_dpo_v2.py), with more optimizer steps and LoRA
checkpoints saved along the way, so an earlier checkpoint can be picked on the dev
prompts without retraining.

Usage:
  python 17_train_dpo.py <run> <pairs.jsonl>
  e.g. python 17_train_dpo.py v4 v4/pairs.jsonl

Settings can be overridden with environment variables: DPO_EPOCHS, DPO_LR, DPO_BETA,
DPO_GRAD_ACCUM, DPO_SAVE_STEPS.

Writes <run>/adapter/ (checkpoints, final adapter, train_log.json) and the merged model
in ./qwen3_8b_dpo_<run>_merged.
"""
import json
import os
import sys

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

RUN, DATA_FILE = sys.argv[1:3]
BASE_MODEL = "Qwen/Qwen3-8B"
EPOCHS = float(os.environ.get("DPO_EPOCHS", "3"))
LEARNING_RATE = float(os.environ.get("DPO_LR", "1e-5"))
BETA = float(os.environ.get("DPO_BETA", "0.05"))
GRAD_ACCUM = int(os.environ.get("DPO_GRAD_ACCUM", "8"))
SAVE_STEPS = int(os.environ.get("DPO_SAVE_STEPS", "50"))
ADAPTER_DIR = f"{RUN}/adapter"
MERGED_DIR = f"qwen3_8b_dpo_{RUN}_merged"

ds = load_dataset("json", data_files=DATA_FILE, split="train").select_columns(["prompt", "chosen", "rejected"])
ds = ds.shuffle(seed=0)
total_steps = int(len(ds) / GRAD_ACCUM * EPOCHS)
print(f"{len(ds)} pairs | {EPOCHS} epochs | {total_steps} optimizer steps | lr {LEARNING_RATE} | beta {BETA}", flush=True)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="auto",
)
model.config.use_cache = False

peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

training_args = DPOConfig(
    output_dir=ADAPTER_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=max(1, int(0.05 * total_steps)),
    beta=BETA,
    max_length=8192,
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_only_model=True,
    report_to="none",
    remove_unused_columns=False,
    seed=0,
)

trainer = DPOTrainer(
    model=model,
    args=training_args,
    processing_class=tokenizer,
    train_dataset=ds,
    peft_config=peft_config,
)
trainer.train()

trainer.save_model(f"{ADAPTER_DIR}/final")
with open(f"{ADAPTER_DIR}/train_log.json", "w") as f:
    json.dump(trainer.state.log_history, f, indent=1)

print("Merging the final adapter into the base model...", flush=True)
merged = trainer.model.merge_and_unload()
merged.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)
print(f"Merged model saved in ./{MERGED_DIR}")
