"""Build the v4 prompts: news summarization and web question answering, RAGTruth style.

v4 follows the recipe Latent describes for its FACTS Grounding result: train on news and
web prompts (CNN/DailyMail and MS MARCO), with several attempts per prompt ranked by how
grounded they are. This script builds 1,500 prompts per source for training and 150 per
source held out as a dev set.

Usage: python 18_build_v4_prompts.py
Writes v4/prompts.jsonl with, for each prompt, the user turn (`prompt`) and the two fields
the grounding judge needs (`user_request`, `document`).
"""
import json
import os
import random

from datasets import load_dataset

SEED = 0
N_TRAIN, N_DEV = 1500, 150
OUT_FILE = "v4/prompts.jsonl"

records = []

# News: summarize an article within a word limit, as in RAGTruth's summarization task.
cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train[:8000]")
taken = 0
for row in cnn:
    if taken == N_TRAIN + N_DEV:
        break
    article = row["article"].strip()
    words = len(article.split())
    if not 200 <= words <= 900:
        continue
    limit = min(200, max(40, round(words / 4)))
    request = f"Summarize the following news within {limit} words:"
    records.append(
        {
            "source": "cnn",
            "split": "train" if taken < N_TRAIN else "dev",
            "prompt": f"{request}\n{article}\noutput:",
            "user_request": request,
            "document": article,
        }
    )
    taken += 1
assert taken == N_TRAIN + N_DEV, taken

# Web: answer a search query from three passages, as in RAGTruth's question answering task.
marco = load_dataset("microsoft/ms_marco", "v1.1", split="train[:8000]")
taken = 0
for row in marco:
    if taken == N_TRAIN + N_DEV:
        break
    texts, selected = row["passages"]["passage_text"], row["passages"]["is_selected"]
    if len(texts) < 3:
        continue
    # Three passages: the ones marked as relevant first, then the others, kept in document order.
    order = sorted(range(len(texts)), key=lambda k: (-selected[k], k))[:3]
    passages = [texts[k].strip() for k in sorted(order)]
    question = row["query"].strip()
    listed = "\n".join(f"passage {n}:{p}" for n, p in enumerate(passages, 1))
    records.append(
        {
            "source": "marco",
            "split": "train" if taken < N_TRAIN else "dev",
            "prompt": (
                f"Briefly answer the following question:\n{question}\n"
                "Bear in mind that your response should be strictly based on the following three passages:\n"
                f"{listed}\n"
                "In case the passages do not contain the necessary information to answer the question, "
                'please reply with: "Unable to answer based on given passages."\noutput:'
            ),
            "user_request": question,
            "document": "\n\n".join(passages),
        }
    )
    taken += 1
assert taken == N_TRAIN + N_DEV, taken

random.Random(SEED).shuffle(records)
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
with open(OUT_FILE, "w") as f:
    for k, rec in enumerate(records):
        f.write(json.dumps({"id": f"v4-{k:05d}", **rec}) + "\n")

n_train = sum(r["split"] == "train" for r in records)
print(f"Wrote {len(records)} prompts to {OUT_FILE} ({n_train} train, {len(records) - n_train} dev)")
