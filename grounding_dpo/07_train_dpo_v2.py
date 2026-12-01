import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

BASE_MODEL = "Qwen/Qwen3-8B"
DATA_FILE = "dpo_v2_minimal_pairs.jsonl"
ADAPTER_DIR = "qwen3_8b_dpo_v2_adapter"
MERGED_DIR = "qwen3_8b_dpo_v2_merged"

ds = load_dataset("json", data_files=DATA_FILE, split="train")
print(f"Dataset cargado: {len(ds)} pares mínimos")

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
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,  # batch efectivo = 16 (~66 pasos totales)
    learning_rate=1e-5,
    lr_scheduler_type="cosine",
    warmup_steps=7,
    beta=0.05,
    max_length=8192,
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
)

trainer = DPOTrainer(
    model=model,
    args=training_args,
    processing_class=tokenizer,
    train_dataset=ds,
    peft_config=peft_config,
)

trainer.train()

print("Mergeando LoRA con el modelo base...")
merged_model = trainer.model.merge_and_unload()
merged_model.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)
print(f"Modelo listo para vLLM en: ./{MERGED_DIR}")

