"""Train Qwen3-8B with DPO on the v1 pairs (LoRA, rank 16) and merge the adapter.

Usage: python 04_train_dpo.py   # needs the GPU
Reads dpo_pairs.jsonl. Writes the merged model to ./qwen3-8b-dpo-merged.
"""
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig

MODEL_ID = "Qwen/Qwen3-8B"
OUTPUT_DIR = "./qwen3-8b-dpo-lora"
MERGED_DIR = "./qwen3-8b-dpo-merged"

dataset = load_dataset("json", data_files="dpo_pairs.jsonl", split="train")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map="auto"
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

training_args = DPOConfig(
    output_dir=OUTPUT_DIR,
    beta=0.1,
    learning_rate=5e-6,
    lr_scheduler_type="cosine",
    warmup_steps=8,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    num_train_epochs=1,
    bf16=True,
    gradient_checkpointing=True,
    max_length=2560,
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)

trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

trainer.train()

merged_model = trainer.model.merge_and_unload()
merged_model.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)
print(f"Merged model saved to {MERGED_DIR}")

