"""Score the rollouts with the probe and build the probe-guided DPO pairs (v1).

Same selection rule as grounding_dpo/03_score_pairs.py: for each prompt keep the pair
with the largest risk gap, provided the gap is at least 0.05 and the two answers are
within 15% of each other's length. Answers that hit the generation cap are left out,
so a truncated answer never becomes a training target.

Usage: python 03_score_pairs.py [--limit N]
Reads rollouts.jsonl and probe.joblib, writes dpo_pairs.jsonl.
"""
import unsloth  # noqa: F401  (must be imported before transformers)
import json
import sys

import joblib
import numpy as np
from tqdm import tqdm

from common import load_train_model, render_prompt, response_activations

MIN_SCORE_DIFF = 0.05
MAX_LEN_RATIO = 0.15
MAX_LENGTH = 4096
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None

saved = joblib.load("probe.joblib")
probe, visit = saved["probe"], saved["visit"]
print(f"Probe on visit {visit} ({saved['label']}), test AUROC {saved['test_auroc']:.3f}")

model, processor = load_train_model(max_seq_length=MAX_LENGTH)
tokenizer = processor.tokenizer


def score_response(prompt: str, response: str) -> float:
    prompt_text = render_prompt(tokenizer, [{"role": "user", "content": prompt}])
    vec = response_activations(model, tokenizer, prompt_text, response, MAX_LENGTH)[visit].numpy()
    return float(probe.predict_proba(vec.reshape(1, -1).astype(np.float32))[0, 1])


with open("rollouts.jsonl") as f:
    rows = [json.loads(line) for line in f][:LIMIT]

pairs = []
for row in tqdm(rows, desc="scoring rollouts"):
    prompt = row["prompt"]
    scored = []
    for resp, reason in zip(row["responses"], row["finish_reasons"]):
        if reason == "length" or len(resp.split()) < 5:
            continue
        scored.append((score_response(prompt, resp), resp))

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
        pairs.append(
            {
                "source": row["source"],
                "prompt": [{"role": "user", "content": prompt}],
                "chosen": [{"role": "assistant", "content": best_pair[0]}],
                "rejected": [{"role": "assistant", "content": best_pair[1]}],
                "score_gap": best_pair[2],
            }
        )

with open("dpo_pairs.jsonl", "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

gaps = [p["score_gap"] for p in pairs]
print(f"Wrote {len(pairs)} pairs from {len(rows)} prompts to dpo_pairs.jsonl")
if gaps:
    print(f"risk gap: mean {np.mean(gaps):.2f}, median {np.median(gaps):.2f}")
