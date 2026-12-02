"""DPO on Inkling 2 Mini with Unsloth (QLoRA) and TRL's DPOTrainer.

One script for both pair sets, with the hyperparameters of the Qwen3-8B runs:

  python 05_train_dpo.py v1    # probe-guided pairs  (dpo_pairs.jsonl)            -> adapters/dpo_v1
  python 05_train_dpo.py v2    # minimal-edit pairs  (dpo_v2_minimal_pairs.jsonl) -> adapters/dpo_v2

Options: --max-steps N (short run), --seed N.

What differs from grounding_dpo/04 and 07:
  - the model is loaded by Unsloth in 4-bit (see common.load_train_model for why)
  - LoRA goes on the attention projections only. The routed experts are left frozen so
    that 06_merge_lora.py can write a checkpoint vLLM is able to serve: vLLM runs the
    experts in their released NVFP4 / MXFP8 form and rejects bf16 expert weights, which
    is what merging an expert LoRA produces.
  - every pair is rendered with reasoning_effort="none". The prompt then ends in
    <|message_model|> and both completions start with <|content_text|>, which is exactly
    what the generation scripts prefill, so training and inference see the same tokens.
  - no bf16 / gradient_checkpointing flags on the trainer: Unsloth picks the dtype and
    applies its own checkpointing to the looped layers.
  - a short warm-up before training, needed for the long v2 pairs (see warm_up below).

It saves the LoRA adapter only. Run 06_merge_lora.py to get a servable model.
"""
import unsloth  # noqa: F401  (must be imported before transformers)
import json
import os
import sys
import time

import torch
from datasets import load_dataset
from torch.utils.data import SequentialSampler
from trl import DPOConfig, DPOTrainer
from unsloth import FastModel

from common import CHAT_TEMPLATE_KWARGS, load_train_model

PRESETS = {
    "v1": dict(
        data="dpo_pairs.jsonl",
        r=16,
        lora_alpha=32,
        beta=0.1,
        learning_rate=5e-6,
        warmup_steps=8,
        epochs=1,
        max_length=2560,
        logging_steps=10,
    ),
    "v2": dict(
        data="dpo_v2_minimal_pairs.jsonl",
        r=32,
        lora_alpha=64,
        beta=0.05,
        learning_rate=1e-5,
        warmup_steps=7,
        epochs=2,
        max_length=8192,
        logging_steps=5,
    ),
}


def flag(name: str, default: int) -> int:
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


class InOrderDPOTrainer(DPOTrainer):
    def _get_train_sampler(self, *args, **kwargs):
        return SequentialSampler(self.train_dataset)


def warm_up(trainer: DPOTrainer, processor, n_pairs: int = 12) -> None:
    """Run a few pairs through the model, shortest first, with a learning rate of 0.

    Without this the run can die on its first batch. When the first batch a process sees
    is long (two sequences of about 7,500 tokens), that step asks for more than the 80 GB
    of the card. The same batch peaks at 53 GiB once shorter ones have gone through. We
    did not find which one-time setup in the stack is responsible; a different shuffle
    seed only moves the problem. Stepping up to the longest pair in the data avoids it
    and changes no weight.
    """
    data = trainer.train_dataset
    lengths = [len(x["prompt_ids"]) + max(len(x["chosen_ids"]), len(x["rejected_ids"])) for x in data]
    order = sorted(range(len(data)), key=lengths.__getitem__)
    n_pairs = min(n_pairs, len(order))
    if n_pairs < 2:
        return
    picks = sorted(
        {order[round(i * (len(order) - 1) / (n_pairs - 1))] for i in range(n_pairs)}, key=lengths.__getitem__
    )
    print("warm-up on pairs of", [lengths[i] for i in picks], "tokens", flush=True)
    InOrderDPOTrainer(
        model=trainer.model,
        args=DPOConfig(
            output_dir=f"{trainer.args.output_dir}/warm_up",
            learning_rate=0.0,
            max_steps=len(picks),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            beta=trainer.args.beta,
            max_length=trainer.args.max_length,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=data.select(picks).select_columns(["prompt", "chosen", "rejected", "chat_template_kwargs"]),
        processing_class=processor,
    ).train()


variant = sys.argv[1]
cfg = PRESETS[variant]
SEED = flag("--seed", 3407)
MAX_STEPS = flag("--max-steps", -1)
ADAPTER_DIR = f"adapters/dpo_{variant}"

if not os.path.exists(cfg["data"]) or os.path.getsize(cfg["data"]) == 0:
    sys.exit(f"{cfg['data']} is missing or empty: build the pairs first.")
dataset = load_dataset("json", data_files=cfg["data"], split="train")
dataset = dataset.select_columns(["prompt", "chosen", "rejected"])
dataset = dataset.map(lambda _: {"chat_template_kwargs": CHAT_TEMPLATE_KWARGS})
print(f"{len(dataset)} pairs from {cfg['data']}")

model, processor = load_train_model(max_seq_length=cfg["max_length"])
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,  # q, k, v, o and the attention output gate
    finetune_mlp_modules=False,  # the routed experts stay frozen (see the docstring)
    r=cfg["r"],
    lora_alpha=cfg["lora_alpha"],
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
)
model.print_trainable_parameters()

training_args = DPOConfig(
    output_dir=f"{ADAPTER_DIR}/trainer",
    beta=cfg["beta"],
    learning_rate=cfg["learning_rate"],
    lr_scheduler_type="cosine",
    warmup_steps=cfg["warmup_steps"],
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,  # effective batch of 16 pairs
    num_train_epochs=cfg["epochs"],
    max_steps=MAX_STEPS,
    max_length=cfg["max_length"],
    logging_steps=cfg["logging_steps"],
    save_strategy="no",
    report_to="none",
    seed=SEED,
)

trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=processor,
)
kept = len(trainer.train_dataset)
if kept < len(dataset):
    print(f"{len(dataset) - kept} pairs dropped: their prompt alone fills max_length={cfg['max_length']}")

warm_up(trainer, processor)

torch.cuda.reset_peak_memory_stats()
start = time.time()
trainer.train()
elapsed = time.time() - start
steps = trainer.state.global_step
print(
    f"{steps} optimizer steps in {elapsed / 60:.1f} min ({elapsed / max(steps, 1):.1f} s/step), "
    f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
)

model.save_pretrained(ADAPTER_DIR)
processor.save_pretrained(ADAPTER_DIR)
with open(f"{ADAPTER_DIR}/training_log.json", "w") as f:
    json.dump(trainer.state.log_history, f, indent=2)
print(f"Adapter saved to {ADAPTER_DIR}. Next: python 06_merge_lora.py {ADAPTER_DIR} models/inkling2mini_dpo_{variant}")
