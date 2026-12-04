"""Build the v1 DPO pairs: score every sampled answer with the probe and pair a low-risk
answer with a high-risk one.

Per prompt, keeps the two answers with the largest gap in probe score, among those with a
gap of at least MIN_SCORE_DIFF and word counts within MAX_LEN_RATIO of each other. The
lower-risk answer is `chosen`. Answers under 5 words are ignored.

Usage: python 03_score_pairs.py   # needs the GPU
Reads rollouts.jsonl and probe.joblib. Writes dpo_pairs.jsonl with
{prompt, chosen, rejected, score_gap}.
"""
import json
import torch
import joblib
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen3-8B"
MIN_SCORE_DIFF = 0.05
MAX_LEN_RATIO = 0.15

saved = joblib.load("probe.joblib")
probe = saved["probe"]
TARGET_LAYER = saved["layer"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
)
model.eval()

@torch.no_grad()
def score_response(prompt: str, response: str) -> float:
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = prompt_text + response
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    full_inputs = tokenizer(
        full_text, return_tensors="pt", truncation=True, max_length=4096
    ).to(model.device)

    resp_start = min(len(prompt_ids), full_inputs.input_ids.shape[1] - 1)
    outputs = model(**full_inputs, output_hidden_states=True)
    vec = outputs.hidden_states[TARGET_LAYER][0, resp_start:, :].mean(dim=0).float().cpu().numpy()
    return float(probe.predict_proba(vec.reshape(1, -1))[0, 1])

pairs = []
with open("rollouts.jsonl") as f:
    rows = [json.loads(line) for line in f]

for row in tqdm(rows, desc="Scoring rollouts"):
    prompt = row["prompt"]
    scored = []
    for resp in row["responses"]:
        if len(resp.split()) < 5:
            continue
        risk = score_response(prompt, resp)
        scored.append((risk, resp))

    if len(scored) < 2:
        continue

    scored.sort(key=lambda x: x[0])
    best_pair = None
    best_gap = 0.0

    for i in range(len(scored)):
        for j in range(len(scored) - 1, i, -1):
            r_low, chosen = scored[i]
            r_high, rejected = scored[j]
            gap = r_high - r_low
            if gap < MIN_SCORE_DIFF:
                continue
            len_c, len_r = len(chosen.split()), len(rejected.split())
            if abs(len_c - len_r) / max(len_c, len_r) <= MAX_LEN_RATIO:
                if gap > best_gap:
                    best_gap = gap
                    best_pair = (chosen, rejected, gap)

    if best_pair:
        pairs.append({
            "prompt": [{"role": "user", "content": prompt}],
            "chosen": [{"role": "assistant", "content": best_pair[0]}],
            "rejected": [{"role": "assistant", "content": best_pair[1]}],
            "score_gap": best_pair[2],
        })

with open("dpo_pairs.jsonl", "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

print(f"Generated {len(pairs)} clean DPO pairs in dpo_pairs.jsonl")

