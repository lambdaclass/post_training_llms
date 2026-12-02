"""Shared helpers for sentence-level grounding judgments, used by the v3 scripts.

Same judge prompt and verdict rule as 11_judge_facts.py (kept exactly as it was run):
the `json` prompt that ships with FACTS Grounding labels every sentence, and an answer
is grounded only if no sentence is unsupported or contradictory.
"""
import csv
import json
import os
import re
import sys
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from huggingface_hub import hf_hub_download

VALID_LABELS = {"supported", "unsupported", "contradictory", "no_rad"}
BAD_LABELS = {"unsupported", "contradictory"}
MAX_TOKENS = 16000
BATCH_CHUNK = 2000  # requests per batch, to stay far below the 256 MB batch limit
# USD per million tokens (input, output) at standard rates. Batches cost half.
PRICES = {
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


def judge_template() -> str:
    csv.field_size_limit(sys.maxsize)
    path = hf_hub_download("google/FACTS-grounding-public", "evaluation_prompts.csv", repo_type="dataset")
    with open(path, newline="", encoding="utf-8") as f:
        return {r["evaluation_method"]: r["evaluation_prompt"] for r in csv.DictReader(f)}["json"]


def build_judge_prompt(template: str, user_request: str, context_document: str, response: str) -> str:
    fields = {"user_request": user_request, "context_document": context_document, "response": response}
    return re.sub(r"\{\{(user_request|context_document|response)\}\}", lambda m: fields[m.group(1)], template)


def parse_sentences(text: str) -> list:
    """Every JSON object with a `label` in the judge output, whatever the wrapping."""
    decoder = json.JSONDecoder()
    out, i = [], 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("label"), str):
            obj["label"] = obj["label"].strip().lower()
            out.append(obj)
        i = end


def verdict(labels: list, stop_reason: str):
    """True = grounded, False = not grounded, None = no usable verdict."""
    if any(label in BAD_LABELS for label in labels):
        return False  # one bad sentence is decisive, even if the output was cut short
    if not labels or stop_reason != "end_turn" or any(label not in VALID_LABELS for label in labels):
        return None
    return True


def message_text(msg) -> str:
    return "".join(b.text for b in msg.content if b.type == "text")


def parse_judgment(msg) -> dict:
    """Verdict, sentence labels and flagged sentences from one judge response."""
    sentences = parse_sentences(message_text(msg))
    labels = [s["label"] for s in sentences]
    return {
        "grounded": verdict(labels, msg.stop_reason),
        "labels": labels,
        "flagged": [
            {"sentence": s.get("sentence", ""), "label": s["label"], "rationale": s.get("rationale", "")}
            for s in sentences
            if s["label"] in BAD_LABELS
        ],
    }


def load_jsonl(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, f)}


def run_stage(client, out_file: str, model: str, prompts: dict, parse, direct: bool = False) -> dict:
    """Send every prompt whose id is not yet in `out_file` to `model`; return all records by id.

    `direct=True` uses concurrent synchronous calls (for pilots); otherwise the Batches API.
    Each record is {id, **parse(message), stop_reason, input_tokens, output_tokens}.
    """
    records = load_jsonl(out_file)
    todo = {i: p for i, p in prompts.items() if i not in records}
    print(f"\n[{os.path.basename(out_file)}] {len(prompts)} wanted, {len(todo)} to run with {model}", flush=True)
    if todo:
        if direct:
            from concurrent.futures import ThreadPoolExecutor

            def safe_call(prompt):
                try:
                    return call_direct(client, model, prompt)
                except anthropic.APIError as e:
                    print(f"call failed: {type(e).__name__}", flush=True)
                    return None

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = dict(zip(todo, pool.map(safe_call, todo.values())))
            messages = {i: msg for i, msg in results.items() if msg is not None}
        else:
            messages = run_batch(client, model, todo, out_file + ".batch")
        with open(out_file, "a") as f:
            for i, msg in messages.items():
                rec = {
                    "id": i,
                    **parse(msg),
                    "stop_reason": msg.stop_reason,
                    "input_tokens": msg.usage.input_tokens,
                    "output_tokens": msg.usage.output_tokens,
                }
                records[i] = rec
                f.write(json.dumps(rec) + "\n")
    return records


def stage_cost(records: dict, ids, model: str, batch: bool) -> tuple:
    """(calls, USD) for the records of `ids` that exist."""
    used = [records[i] for i in ids if i in records]
    usd = cost_usd(model, sum(r["input_tokens"] for r in used), sum(r["output_tokens"] for r in used), batch)
    return len(used), usd


def cost_usd(model: str, input_tokens: float, output_tokens: float, batch: bool) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6 * (0.5 if batch else 1.0)


def call_direct(client: anthropic.Anthropic, model: str, prompt: str):
    """One synchronous call at the model's API defaults. Streaming avoids HTTP timeouts."""
    with client.messages.stream(
        model=model, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": prompt}]
    ) as stream:
        return stream.get_final_message()


def run_batch(client: anthropic.Anthropic, model: str, prompts: dict, state_file: str) -> dict:
    """Run {custom_id: prompt} through the Message Batches API and return {custom_id: message}.

    The batch ids are kept in `state_file`, so a restarted script resumes polling instead of
    paying twice. Requests that fail, expire or are refused are simply missing from the result.
    No fallback model is used: every answer comes from `model`.
    """
    if os.path.exists(state_file):
        with open(state_file) as f:
            batch_ids = json.load(f)
        print(f"Resuming {len(batch_ids)} batch(es) from {state_file}", flush=True)
    else:
        ids = list(prompts)
        batch_ids = []
        for start in range(0, len(ids), BATCH_CHUNK):
            chunk = ids[start : start + BATCH_CHUNK]
            batch = client.messages.batches.create(
                requests=[
                    Request(
                        custom_id=cid,
                        params=MessageCreateParamsNonStreaming(
                            model=model, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": prompts[cid]}]
                        ),
                    )
                    for cid in chunk
                ]
            )
            batch_ids.append(batch.id)
            with open(state_file, "w") as f:
                json.dump(batch_ids, f)
            print(f"Submitted batch {batch.id} with {len(chunk)} requests", flush=True)

    while True:
        try:
            batches = [client.messages.batches.retrieve(b) for b in batch_ids]
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
            print(f"transient error while polling ({type(e).__name__}); retrying", flush=True)
            time.sleep(60)
            continue
        done = sum(b.request_counts.succeeded + b.request_counts.errored + b.request_counts.expired + b.request_counts.canceled for b in batches)
        left = sum(b.request_counts.processing for b in batches)
        print(f"[{time.strftime('%H:%M:%S')}] finished={done} processing={left}", flush=True)
        if all(b.processing_status == "ended" for b in batches):
            break
        time.sleep(60)

    messages, failed = {}, 0
    for batch_id in batch_ids:
        for item in client.messages.batches.results(batch_id):
            if item.result.type == "succeeded":
                messages[item.custom_id] = item.result.message
            else:
                failed += 1
    os.remove(state_file)
    if failed:
        print(f"{failed} requests did not succeed", flush=True)
    return messages
