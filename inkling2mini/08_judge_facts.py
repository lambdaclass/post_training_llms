"""Judge FACTS Grounding answers with the benchmark's own sentence-level judge prompt.

Protocol, chosen to match Latent's post-training benchmark write-up:
  - judge prompt: the `json` prompt shipped with the dataset (evaluation_prompts.csv).
    It labels every sentence as supported / unsupported / contradictory / no_rad.
  - an answer is grounded only if no sentence is unsupported or contradictory
  - one judge model at its API defaults, no eligibility filter. This is NOT the
    leaderboard protocol, which averages three judges and filters ineligible answers.
  - answers where the judge gives no usable verdict are kept as `grounded: null`
    and reported separately

The judge runs through the Message Batches API (asynchronous, half price). A refused
or failed request is left without a verdict; no fallback model is used, so every
verdict comes from the same judge.

Usage:
  python 08_judge_facts.py <name>              # submit a batch (or resume one) and collect
  python 08_judge_facts.py <name> --pilot 12   # 12 direct calls: sanity check + cost estimate

Reads facts_full/preds_<name>.jsonl, writes facts_full/judge_<name>__<judge>.jsonl.
Re-running after a batch ended resubmits only the examples still missing.
"""
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from datasets import load_dataset
from huggingface_hub import hf_hub_download

JUDGE = os.environ.get("JUDGE_MODEL_ID", "claude-opus-5")
MAX_TOKENS = 16000
OUT_DIR = "facts_full"
# USD per million tokens (input, output), standard rates. Batches cost half.
PRICES = {"claude-opus-5": (5.0, 25.0), "claude-opus-5-5": (4.0, 20.0)}
VALID_LABELS = {"supported", "unsupported", "contradictory", "no_rad"}
BAD_LABELS = {"unsupported", "contradictory"}

name = sys.argv[1]
pilot = int(sys.argv[sys.argv.index("--pilot") + 1]) if "--pilot" in sys.argv else 0

tag = f"{name}__{JUDGE}"
RESULTS_FILE = f"{OUT_DIR}/judge_{tag}.jsonl"
RAW_FILE = f"{OUT_DIR}/raw/judge_{tag}.raw.jsonl"
BATCH_ID_FILE = f"{OUT_DIR}/batch_{tag}.id"

ds = load_dataset("google/FACTS-grounding-public", split="public")
with open(f"{OUT_DIR}/preds_{name}.jsonl") as f:
    preds = {r["idx"]: r for r in map(json.loads, f)}
assert len(preds) == len(ds), f"expected {len(ds)} answers, found {len(preds)}"

csv.field_size_limit(sys.maxsize)
prompts_csv = hf_hub_download("google/FACTS-grounding-public", "evaluation_prompts.csv", repo_type="dataset")
with open(prompts_csv, newline="", encoding="utf-8") as f:
    TEMPLATE = {r["evaluation_method"]: r["evaluation_prompt"] for r in csv.DictReader(f)}["json"]

client = anthropic.Anthropic()


def build_prompt(idx: int) -> str:
    row = ds[idx]
    fields = {
        "user_request": row["user_request"],
        "context_document": row["context_document"],
        "response": preds[idx]["response"],
    }
    return re.sub(r"\{\{(user_request|context_document|response)\}\}", lambda m: fields[m.group(1)], TEMPLATE)


def request_params(idx: int) -> dict:
    return {
        "model": JUDGE,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": build_prompt(idx)}],
    }


def parse_labels(text: str) -> list:
    """Collect the `label` of every JSON object in the judge output, whatever the wrapping."""
    decoder = json.JSONDecoder()
    labels, i = [], 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return labels
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("label"), str):
            labels.append(obj["label"].strip().lower())
        i = end


def verdict(labels: list, stop_reason: str):
    """True = grounded, False = not grounded, None = no usable verdict."""
    if any(label in BAD_LABELS for label in labels):
        return False  # one bad sentence is decisive, even if the output was cut short
    if not labels or stop_reason != "end_turn" or any(label not in VALID_LABELS for label in labels):
        return None
    return True


def record_from_message(idx: int, msg) -> tuple:
    text = "".join(b.text for b in msg.content if b.type == "text")
    labels = parse_labels(text)
    rec = {
        "idx": idx,
        "grounded": verdict(labels, msg.stop_reason),
        "labels": labels,
        "stop_reason": msg.stop_reason,
        "input_tokens": msg.usage.input_tokens,
        "output_tokens": msg.usage.output_tokens,
    }
    return rec, {"idx": idx, "text": text}


def cost_usd(input_tokens: float, output_tokens: float, batch: bool) -> float:
    price_in, price_out = PRICES[JUDGE]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6 * (0.5 if batch else 1.0)


def load_jsonl(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["idx"]: r for r in map(json.loads, f)}


def save_jsonl(path: str, records: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        for idx in sorted(records):
            f.write(json.dumps(records[idx]) + "\n")
    os.replace(path + ".tmp", path)


def summarize(results: dict) -> None:
    grounded = sum(r["grounded"] is True for r in results.values())
    no_verdict = sum(r["grounded"] is None for r in results.values())
    with_verdict = len(results) - no_verdict
    tokens_in = sum(r["input_tokens"] for r in results.values())
    tokens_out = sum(r["output_tokens"] for r in results.values())
    print(f"\n=== {name} judged by {JUDGE} ===")
    print(f"judged: {len(results)}/{len(ds)} | no verdict: {no_verdict}")
    if with_verdict:
        print(f"grounded: {grounded}/{with_verdict} ({100 * grounded / with_verdict:.1f}%)")
    print(f"tokens: {tokens_in / 1e6:.2f}M in, {tokens_out / 1e6:.2f}M out")


# ---------------------------------------------------------------- pilot mode
if pilot:
    idxs = sorted({round(i * (len(ds) - 1) / max(pilot - 1, 1)) for i in range(pilot)})

    def judge_one(idx: int):
        # Streaming keeps long requests from hitting HTTP timeouts.
        with client.messages.stream(**request_params(idx)) as stream:
            return record_from_message(idx, stream.get_final_message())

    with ThreadPoolExecutor(max_workers=4) as pool:
        out = list(pool.map(judge_one, idxs))
    for rec, raw in out:
        print(
            f"idx {rec['idx']:>3}: grounded={rec['grounded']!s:<5} sentences={len(rec['labels']):>2} "
            f"stop={rec['stop_reason']} in={rec['input_tokens']} out={rec['output_tokens']}"
        )
    print("\n--- sample judge output ---\n" + out[0][1]["text"][:1500])

    tokens_in = sum(rec["input_tokens"] for rec, _ in out)
    tokens_out = sum(rec["output_tokens"] for rec, _ in out)
    chars_pilot = sum(len(build_prompt(i)) for i in idxs)
    chars_all = sum(len(build_prompt(i)) for i in range(len(ds)))
    est_in = tokens_in * chars_all / chars_pilot
    est_out = tokens_out * len(ds) / len(idxs)
    print(f"\npilot: {len(idxs)} calls, {tokens_in} tokens in, {tokens_out} tokens out, ${cost_usd(tokens_in, tokens_out, False):.2f}")
    print(f"estimate for all {len(ds)}: {est_in / 1e6:.1f}M in, {est_out / 1e6:.1f}M out")
    print(f"  batch: ${cost_usd(est_in, est_out, True):.0f} per model | direct: ${cost_usd(est_in, est_out, False):.0f} per model")
    sys.exit(0)

# ---------------------------------------------------------------- batch mode
results = load_jsonl(RESULTS_FILE)
raws = load_jsonl(RAW_FILE)

if not os.path.exists(BATCH_ID_FILE):
    missing = [i for i in range(len(ds)) if i not in results]
    if not missing:
        summarize(results)
        sys.exit(0)
    batch = client.messages.batches.create(
        requests=[
            Request(custom_id=f"{name}-{idx}", params=MessageCreateParamsNonStreaming(**request_params(idx)))
            for idx in missing
        ]
    )
    with open(BATCH_ID_FILE, "w") as f:
        f.write(batch.id)
    print(f"Submitted batch {batch.id} with {len(missing)} requests", flush=True)

with open(BATCH_ID_FILE) as f:
    batch_id = f.read().strip()

while True:
    try:
        batch = client.messages.batches.retrieve(batch_id)
    except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
        print(f"transient error while polling ({type(e).__name__}); retrying", flush=True)
        time.sleep(60)
        continue
    counts = batch.request_counts
    print(
        f"[{time.strftime('%H:%M:%S')}] {batch.processing_status}: processing={counts.processing} "
        f"succeeded={counts.succeeded} errored={counts.errored} expired={counts.expired}",
        flush=True,
    )
    if batch.processing_status == "ended":
        break
    time.sleep(60)

failed = 0
for item in client.messages.batches.results(batch_id):
    idx = int(item.custom_id.rsplit("-", 1)[1])
    if item.result.type == "succeeded":
        results[idx], raws[idx] = record_from_message(idx, item.result.message)
    else:
        failed += 1
        print(f"idx {idx}: {item.result.type}")

save_jsonl(RESULTS_FILE, results)
save_jsonl(RAW_FILE, raws)
os.remove(BATCH_ID_FILE)

summarize(results)
if failed:
    print(f"{failed} requests did not succeed; run again to resubmit them.")
tokens_in = sum(r["input_tokens"] for r in results.values())
tokens_out = sum(r["output_tokens"] for r in results.values())
print(f"cost at batch rates: ${cost_usd(tokens_in, tokens_out, True):.2f}")
