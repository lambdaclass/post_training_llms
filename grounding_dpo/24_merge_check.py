"""Measure how much of a LoRA update survives being merged into bf16 weights.

`04`, `07` and `17` load the base model in bfloat16 and finish with `merge_and_unload()`.
A bf16 number keeps 8 significant bits, so neighbouring values are 0.4% to 0.8% apart. A
trained update much smaller than that is rounded away in most entries, and the merged model
is no longer the model that was trained.

For every matrix the adapter touches, this compares the base weight, the merged weight and
the exact update from the adapter (scale * B @ A, in float32).

Usage:
  python 24_merge_check.py <base_hf_id_or_dir> <merged_dir> [<adapter_dir>]
  e.g. python 24_merge_check.py Qwen/Qwen3-8B qwen3_8b_dpo_v4_merged v4/adapter/final

Without an adapter directory it only compares the merged weights with the base weights,
over the attention and MLP projection matrices.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file

BASE, MERGED_DIR = sys.argv[1:3]
ADAPTER_DIR = sys.argv[3] if len(sys.argv) > 3 else None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Weights:
    """Tensors by name, read from the .safetensors files of one model directory."""

    def __init__(self, directory: str):
        self.handles = {path: safe_open(path, "pt") for path in glob.glob(f"{directory}/*.safetensors")}
        self.file_of = {key: path for path, handle in self.handles.items() for key in handle.keys()}

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.handles[self.file_of[key]].get_tensor(key).to(DEVICE)


base = Weights(BASE if os.path.isdir(BASE) else snapshot_download(BASE, allow_patterns=["*.safetensors"]))
merged = Weights(MERGED_DIR)

if ADAPTER_DIR:
    with open(f"{ADAPTER_DIR}/adapter_config.json") as f:
        cfg = json.load(f)
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    adapter = load_file(f"{ADAPTER_DIR}/adapter_model.safetensors")
    # weight name in the model -> name of its lora_A tensor
    targets = {
        key.replace("base_model.model.", "").replace(".lora_A.weight", ".weight"): key
        for key in adapter
        if ".lora_A." in key
    }
else:
    targets = {key: None for key in merged.file_of if key.endswith("_proj.weight")}

stats = defaultdict(lambda: defaultdict(float))
for name, lora_a in sorted(targets.items()):
    w0, wm = base[name], merged[name]
    assert w0.dtype == wm.dtype == torch.bfloat16, (name, w0.dtype, wm.dtype)
    got = wm.float() - w0.float()  # the update the merged model actually carries
    sums = {
        "matrices": 1,
        "entries": w0.numel(),
        "unchanged": (wm == w0).sum().item(),
        "base_sq": w0.float().pow(2).sum().item(),
        "got_sq": got.pow(2).sum().item(),
    }
    if lora_a:
        a = adapter[lora_a].to(DEVICE, torch.float32)
        b = adapter[lora_a.replace(".lora_A.", ".lora_B.")].to(DEVICE, torch.float32)
        true = scale * (b @ a)  # the update that was trained
        sums["true_sq"] = true.pow(2).sum().item()
        sums["error_sq"] = (got - true).pow(2).sum().item()
        sums["dot"] = (got * true).sum().item()
    for group in (name.split(".")[-2], "all"):
        for key, value in sums.items():
            stats[group][key] += value

header = "| Matrices | Count | Entries identical to base | Change carried by the merged model / base (norm) |"
if ADAPTER_DIR:
    header += " Trained update / base (norm) | Error of the carried update / trained update (norm) | Cosine between the two |"
print(header)
print("|" + "---|" * (header.count("|") - 1))
for group in sorted(stats, key=lambda g: (g == "all", g)):
    s = stats[group]
    row = (
        f"| {group} | {int(s['matrices'])} | {100 * s['unchanged'] / s['entries']:.1f}% "
        f"| {(s['got_sq'] / s['base_sq']) ** 0.5:.5f} |"
    )
    if ADAPTER_DIR:
        row += (
            f" {(s['true_sq'] / s['base_sq']) ** 0.5:.5f} | {(s['error_sq'] / s['true_sq']) ** 0.5:.2f} "
            f"| {s['dot'] / (s['got_sq'] * s['true_sq']) ** 0.5:.2f} |"
        )
    print(row)
