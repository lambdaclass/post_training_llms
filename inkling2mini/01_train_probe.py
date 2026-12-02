"""Train a hallucination probe on Inkling 2 Mini hidden states, one per layer visit.

Same recipe as grounding_dpo/01_train_probe.py (RAGTruth, mean hidden state over the
response tokens, StandardScaler + LogisticRegression), with one difference that the
architecture forces: there is no single "layer 24". Layers 6-17 run three times, so
one forward pass yields 48 hidden states per token. We keep all 48, fit one probe per
visit and report the AUROC of each, which also shows whether the hallucination signal
changes between loop passes.

The visit used downstream is the one with the best AUROC on a validation split carved
out of the training set. The test split is only used to report the final number.

Usage: python 01_train_probe.py [--limit N]     (--limit: quick run on N train rows)
Writes X_*.npy / y_*.npy (features, cached), probe_auroc_by_visit.json, probe.joblib.
"""
import unsloth  # noqa: F401  (must be imported before transformers)
import json
import os
import sys

import joblib
import numpy as np
from datasets import load_dataset
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from common import load_train_model, render_prompt, response_activations, visit_labels

MAX_TRAIN = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 4000
MAX_TEST = min(1000, MAX_TRAIN)
MAX_LENGTH = 4096
VAL_FRACTION = 0.2
N_JOBS = min(16, os.cpu_count() or 1)


def get_label(row) -> int:
    value = row.get("hallucination_labels", "[]")
    if isinstance(value, str):
        value = json.loads(value)
    return 1 if len(value) > 0 else 0


def new_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"))


ds = load_dataset("wandb/RAGTruth-processed")
train_rows = ds["train"].select(range(min(len(ds["train"]), MAX_TRAIN)))
test_rows = ds["test"].select(range(min(len(ds["test"]), MAX_TEST)))
assert len({get_label(r) for r in train_rows}) == 2, "only one class in the training rows"

# ---------------------------------------------------------------- features
if all(os.path.exists(f) for f in ("X_train.npy", "y_train.npy", "X_test.npy", "y_test.npy", "visits.json")):
    print("Loading cached features (delete X_*.npy to recompute).")
    X_train, y_train = np.load("X_train.npy"), np.load("y_train.npy")
    X_test, y_test = np.load("X_test.npy"), np.load("y_test.npy")
    with open("visits.json") as f:
        labels = json.load(f)
else:
    model, processor = load_train_model(max_seq_length=MAX_LENGTH)
    tokenizer = processor.tokenizer
    labels = visit_labels(model.config.get_text_config())

    def extract(rows, desc):
        X, y = [], []
        for row in tqdm(rows, desc=desc):
            prompt = render_prompt(
                tokenizer,
                [{"role": "user", "content": f"Context:\n{row['context']}\n\nQuestion:\n{row['query']}"}],
            )
            X.append(response_activations(model, tokenizer, prompt, row["output"], MAX_LENGTH).numpy())
            y.append(get_label(row))
        # [rows, visits, hidden]; float16 keeps 5,000 rows under 1.2 GB.
        return np.stack(X).astype(np.float16), np.array(y)

    X_train, y_train = extract(train_rows, "train activations")
    X_test, y_test = extract(test_rows, "test activations")
    np.save("X_train.npy", X_train)
    np.save("y_train.npy", y_train)
    np.save("X_test.npy", X_test)
    np.save("y_test.npy", y_test)
    with open("visits.json", "w") as f:
        json.dump(labels, f)
    del model

print(f"train {X_train.shape}, positives {int(y_train.sum())} | test {X_test.shape}, positives {int(y_test.sum())}")

# ---------------------------------------------------------------- one probe per visit
fit_idx, val_idx = train_test_split(
    np.arange(len(y_train)), test_size=VAL_FRACTION, stratify=y_train, random_state=0
)


def evaluate_visit(v: int) -> dict:
    probe = new_probe().fit(X_train[fit_idx, v].astype(np.float32), y_train[fit_idx])
    score = lambda X: probe.predict_proba(X.astype(np.float32))[:, 1]  # noqa: E731
    return {
        "visit": v,
        "label": labels[v],
        "val_auroc": float(roc_auc_score(y_train[val_idx], score(X_train[val_idx, v]))),
        "test_auroc": float(roc_auc_score(y_test, score(X_test[:, v]))),
    }


results = Parallel(n_jobs=N_JOBS)(delayed(evaluate_visit)(v) for v in range(len(labels)))
with open("probe_auroc_by_visit.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nvisit  layer         val AUROC  test AUROC")
for r in results:
    print(f"{r['visit']:>5}  {r['label']:<12}  {r['val_auroc']:.4f}     {r['test_auroc']:.4f}")

# ---------------------------------------------------------------- keep the best visit
best = max(results, key=lambda r: r["val_auroc"])
v = best["visit"]
probe = new_probe().fit(X_train[:, v].astype(np.float32), y_train)
test_auroc = float(roc_auc_score(y_test, probe.predict_proba(X_test[:, v].astype(np.float32))[:, 1]))
train_auroc = float(roc_auc_score(y_train, probe.predict_proba(X_train[:, v].astype(np.float32))[:, 1]))
print(
    f"\nSelected visit {v} ({best['label']}) on validation AUROC {best['val_auroc']:.4f}. "
    f"Refit on all training rows: test AUROC {test_auroc:.4f}, train AUROC {train_auroc:.4f}."
)
joblib.dump({"probe": probe, "visit": v, "label": best["label"], "test_auroc": test_auroc}, "probe.joblib")
print("Saved probe.joblib")
