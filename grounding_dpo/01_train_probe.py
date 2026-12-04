"""Train a hallucination probe on Qwen3-8B activations, with RAGTruth labels.

For each RAGTruth response, takes the layer-24 hidden states averaged over the response
tokens, and fits a logistic regression that separates grounded responses (0) from responses
with a hallucinated span (1).

Usage: python 01_train_probe.py   # needs the GPU
Uses the first 4,000 train rows and the first 1,000 test rows of wandb/RAGTruth-processed.
Writes probe.joblib (the probe and its layer) and X_train.npy, y_train.npy, X_test.npy,
y_test.npy (activations and labels), and prints the AUROC on the test rows.
"""
import json
import torch
import joblib
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

MODEL_ID = "Qwen/Qwen3-8B"
TARGET_LAYER = 24
MAX_SAMPLES = 4000

def get_label(row) -> int:
    val = row.get("hallucination_labels", "[]")
    if isinstance(val, str):
        val = json.loads(val)
    return 1 if len(val) > 0 else 0

ds = load_dataset("wandb/RAGTruth-processed")

# Quick check before loading the model onto the GPU
train_labels_check = [get_label(ds["train"][i]) for i in range(MAX_SAMPLES)]
print("Classes in train (0=grounded, 1=hallucination):", np.unique(train_labels_check, return_counts=True))
assert len(set(train_labels_check)) == 2, "Only one class in train"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
)
model.eval()

@torch.no_grad()
def get_response_activation(prompt: str, response: str) -> np.ndarray:
    messages_prompt = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(
        messages_prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = prompt_text + response

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    full_inputs = tokenizer(
        full_text, return_tensors="pt", truncation=True, max_length=4096
    ).to(model.device)

    resp_start = min(len(prompt_ids), full_inputs.input_ids.shape[1] - 1)
    outputs = model(**full_inputs, output_hidden_states=True)
    resp_hidden = outputs.hidden_states[TARGET_LAYER][0, resp_start:, :]
    return resp_hidden.mean(dim=0).float().cpu().numpy()

def extract_split(split_ds, limit=None):
    X, y = [], []
    subset = split_ds.select(range(min(len(split_ds), limit))) if limit else split_ds
    for row in tqdm(subset, desc="Extracting activations"):
        prompt = f"Context:\n{row['context']}\n\nQuestion:\n{row['query']}"
        response = row["output"]
        X.append(get_response_activation(prompt, response))
        y.append(get_label(row))
    return np.vstack(X), np.array(y)

X_train, y_train = extract_split(ds["train"], limit=MAX_SAMPLES)
X_test, y_test = extract_split(ds["test"], limit=1000)

np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)

probe = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
)
probe.fit(X_train, y_train)

probs = probe.predict_proba(X_test)[:, 1]
print(f"Probe AUROC on RAGTruth test: {roc_auc_score(y_test, probs):.4f}")

joblib.dump({"probe": probe, "layer": TARGET_LAYER}, "probe.joblib")
print("Saved to probe.joblib")

