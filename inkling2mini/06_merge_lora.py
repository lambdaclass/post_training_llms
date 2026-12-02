"""Merge an attention-only LoRA adapter into the released Inkling 2 Mini checkpoint.

  python 06_merge_lora.py adapters/dpo_v2 models/inkling2mini_dpo_v2

Why not Unsloth's `save_pretrained_merged(..., save_method="merged_16bit")`: that export
dequantizes the routed experts to bf16 (53 GB), and vLLM refuses bf16 expert weights for
this architecture ("the Inkling2 experts are NVFP4 / MXFP8"). The attention projections,
on the other hand, are plain bf16 matrices in the released checkpoint. So this script
adds the LoRA deltas to those matrices and copies every other tensor untouched,
experts included. The result has the layout and size of the original (20 GB) and loads
in vLLM and transformers exactly like the base model.

This only works for adapters trained by 05_train_dpo.py (attention projections, no
experts); anything else is refused. Runs on CPU and needs about 25 GB of RAM.
"""
import json
import os
import re
import shutil
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from common import BASE_MODEL

# LoRA target as transformers names it -> tensor name in the released checkpoint.
# Shapes are checked below, so a wrong entry cannot go unnoticed.
TARGETS = {
    "self_attn.q_proj.linear": "attn.wq_du.weight",
    "self_attn.k_proj.linear": "attn.wk_dv.weight",
    "self_attn.v_proj.linear": "attn.wv_dv.weight",
    "self_attn.o_proj.linear": "attn.wo_ud.weight",
    "self_attn.o_proj.gate_proj": "attn.gate_attn.weight",
}
ADAPTER_KEY = re.compile(r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight$")
WEIGHTS_FILE = "model-00001-of-00001.safetensors"

adapter_dir, out_dir = sys.argv[1], sys.argv[2]
if os.path.exists(out_dir) and os.listdir(out_dir):
    sys.exit(f"{out_dir} already exists and is not empty.")

# ---------------------------------------------------------------- adapter -> deltas
with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
    cfg = json.load(f)
unsupported = {
    "peft_type": cfg.get("peft_type") != "LORA",
    "target_parameters (LoRA on the routed experts)": bool(cfg.get("target_parameters")),
    "use_dora": bool(cfg.get("use_dora")),
    "bias": cfg.get("bias", "none") != "none",
    "modules_to_save": bool(cfg.get("modules_to_save")),
    "rank_pattern / alpha_pattern": bool(cfg.get("rank_pattern") or cfg.get("alpha_pattern")),
}
if any(unsupported.values()):
    sys.exit("This adapter cannot be merged here: " + ", ".join(k for k, bad in unsupported.items() if bad))
scaling = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])

factors = {}
for key, tensor in load_file(os.path.join(adapter_dir, "adapter_model.safetensors")).items():
    m = ADAPTER_KEY.match(key)
    if not m or m.group(2) not in TARGETS:
        sys.exit(f"Unexpected adapter tensor: {key}")
    target = f"model.llm.layers.{m.group(1)}.{TARGETS[m.group(2)]}"
    factors.setdefault(target, {})[m.group(3)] = tensor.float()
deltas = {target: (ab["B"] @ ab["A"]) * scaling for target, ab in factors.items()}
print(f"{len(deltas)} LoRA deltas (r={cfg['r']}, scaling={scaling:g}) from {adapter_dir}")

# ---------------------------------------------------------------- base checkpoint
source = BASE_MODEL if os.path.isdir(BASE_MODEL) else snapshot_download(BASE_MODEL)
with open(os.path.join(source, "model.safetensors.index.json")) as f:
    weight_files = set(json.load(f)["weight_map"].values())
if weight_files != {WEIGHTS_FILE}:
    sys.exit(f"Expected a single weights file named {WEIGHTS_FILE}, found {sorted(weight_files)}")

tensors, changed = {}, 0
with safe_open(os.path.join(source, WEIGHTS_FILE), "pt") as f:
    metadata = f.metadata()
    missing = sorted(set(deltas) - set(f.keys()))
    if missing:
        sys.exit(f"{len(missing)} adapter targets are not in the checkpoint, e.g. {missing[:3]}")
    for key in f.keys():
        weight = f.get_tensor(key)
        if key in deltas:
            delta = deltas[key]
            if tuple(delta.shape) != tuple(weight.shape) or weight.dtype != torch.bfloat16:
                sys.exit(f"{key}: delta {tuple(delta.shape)} vs weight {tuple(weight.shape)} {weight.dtype}")
            weight = (weight.float() + delta).to(torch.bfloat16)
            changed += 1
        tensors[key] = weight

os.makedirs(out_dir, exist_ok=True)
save_file(tensors, os.path.join(out_dir, WEIGHTS_FILE), metadata=metadata)
del tensors

# Everything else (configs, quantization metadata, tokenizer, chat template, the draft
# model used for speculative decoding) is copied as it is.
for name in os.listdir(source):
    src = os.path.join(source, name)
    if name in (WEIGHTS_FILE, "README.md") or name.startswith("."):
        continue
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join(out_dir, name))
    else:
        shutil.copyfile(src, os.path.join(out_dir, name))

# ---------------------------------------------------------------- verify what was written
identical = 0
with safe_open(os.path.join(source, WEIGHTS_FILE), "pt") as a, safe_open(os.path.join(out_dir, WEIGHTS_FILE), "pt") as b:
    assert set(a.keys()) == set(b.keys()), "the merged checkpoint has different tensors"
    for key in a.keys():
        x, y = a.get_tensor(key), b.get_tensor(key)
        assert x.dtype == y.dtype and x.shape == y.shape, key
        same = torch.equal(x.view(torch.uint8), y.view(torch.uint8)) if x.dtype.itemsize == 1 else torch.equal(x, y)
        identical += same
        assert same or key in deltas, f"{key} changed but has no LoRA delta"
    total = len(a.keys())
print(f"Merged {changed} tensors; {identical}/{total} tensors are bit-identical to {BASE_MODEL}.")
if total - identical < changed:
    print(f"Note: {changed - (total - identical)} deltas were too small to change the bf16 weight.")
print(f"Model written to {out_dir}")
