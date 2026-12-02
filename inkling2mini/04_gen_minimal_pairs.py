"""Build the minimal-edit DPO pairs (v2).

Same recipe as grounding_dpo/06_gen_dpo_v2.py:
  1. the base model answers a long-form request about each of 800 GovReport documents
     (greedy, FACTS-style system prompt). FACTS itself is never used.
     The cap is 1,536 tokens instead of 768: Inkling 2 Mini writes longer answers to these
     requests, and at 768 almost all of them were cut mid-sentence. Answers that still hit
     the cap are not used, so no pair is built on a truncated answer.
  2. Claude checks each answer against the document and, if it is not fully grounded,
     returns the minimum edit that makes it so. The pair is (edited answer, original).

Runs in the vLLM environment. Step 2 needs ANTHROPIC_API_KEY and no GPU.
Usage: python 04_gen_minimal_pairs.py [--limit N] [--rollouts-only]
  --rollouts-only   stop after step 1, so the GPU is free while step 2 runs later
Writes dpo_v2_rollouts.json, dpo_v2_minimal_pairs.jsonl and dpo_v2_checked_ids.txt.
Step 2 resumes: documents listed in dpo_v2_checked_ids.txt are skipped, and a document
whose call failed is not listed, so running the script again retries it.
"""
import gc
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import anthropic
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common import BASE_MODEL, SYSTEM_PROMPT, clean_answer, has_stray_special_tokens, render_prompt

EDITOR_MODEL = os.environ.get("EDITOR_MODEL_ID", "claude-sonnet-5-5")
EDITOR_WORKERS = int(os.environ.get("EDITOR_WORKERS", "4"))  # concurrent Claude calls
N_DOCS = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 800
MAX_DOC_TOKENS = 6500  # document + answer must fit the DPO max_length of 8,192
MAX_NEW_TOKENS = 1536

ROLLOUTS_FILE = "dpo_v2_rollouts.json"
PAIRS_FILE = "dpo_v2_minimal_pairs.jsonl"
PROGRESS_FILE = "dpo_v2_checked_ids.txt"

REQUEST_TEMPLATES = [
    "Provide a comprehensive summary of the key findings, issues, and conclusions in this document.",
    "List the main challenges or risks described in the document and explain how they are addressed.",
    "Write a structured executive brief covering the background, main analysis, and recommendations from the document.",
    "Identify the primary entities, policies, or programs mentioned in the document and summarize their roles and outcomes.",
    "Explain the causes, evidence, and projected impacts discussed in the document using clear bullet points.",
]

# 1. One on-policy answer per document from the base model
if os.path.exists(ROLLOUTS_FILE):
    print(f"Loading existing rollouts from {ROLLOUTS_FILE}...")
    with open(ROLLOUTS_FILE) as f:
        rollouts = json.load(f)
else:
    ds = load_dataset("ccdv/govreport-summarization", split=f"train[:{N_DOCS}]")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    prompts, rollouts = [], []
    for i, row in enumerate(ds):
        doc_ids = tokenizer.encode(row["report"], add_special_tokens=False)[:MAX_DOC_TOKENS]
        doc_text = tokenizer.decode(doc_ids, skip_special_tokens=True)
        req = REQUEST_TEMPLATES[i % len(REQUEST_TEMPLATES)]
        user_msg = f"Context document:\n{doc_text}\n\nUser request:\n{req}"
        prompts.append(
            render_prompt(
                tokenizer,
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            )
        )
        rollouts.append({"idx": i, "doc": doc_text, "req": req, "user_msg": user_msg})

    llm = LLM(model=BASE_MODEL, max_model_len=8192, gpu_memory_utilization=0.90)
    outputs = llm.generate(
        prompts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, skip_special_tokens=False)
    )
    for meta, out in zip(rollouts, outputs):
        completion = out.outputs[0]
        meta["base_answer"] = clean_answer(completion.text)
        meta["finish_reason"] = completion.finish_reason
        meta["stray_special_tokens"] = has_stray_special_tokens(completion.text)

    with open(ROLLOUTS_FILE, "w") as f:
        json.dump(rollouts, f)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

capped = sum(r["finish_reason"] == "length" for r in rollouts)
stray = sum(r["stray_special_tokens"] for r in rollouts)
print(f"{len(rollouts)} answers: {capped} hit the {MAX_NEW_TOKENS}-token cap, {stray} contain special tokens")
if "--rollouts-only" in sys.argv:
    sys.exit(0)

# 2. Judge and minimally edit in a single Claude call, saving as we go
checked = set()
if os.path.exists(PROGRESS_FILE):
    with open(PROGRESS_FILE) as f:
        checked = {int(line.strip()) for line in f if line.strip()}

client = anthropic.Anthropic()

EDITOR_INSTRUCTIONS = """You are a strict factuality editor for grounding training data.
Evaluate whether EVERY factual claim in the CANDIDATE RESPONSE is fully supported by the DOCUMENT without outside knowledge or unsupported extrapolations.

- If ALL factual claims are supported, reply ONLY with:
{"grounded": true}

- If ANY claim is unsupported, contradicted, or extrapolated, reply ONLY with a JSON object:
{"grounded": false, "corrected_response": "<minimally edited response>"}

Rules for corrected_response:
1. Make the MINIMUM possible edit to the candidate response.
2. Keep the exact same structure, wording, and formatting for all supported parts.
3. ONLY delete or minimally revise the specific unsupported phrases/claims so the entire response is 100% supported by the document.
4. Do not add new explanations, disclaimers, or commentary."""


def parse_json_response(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


write_lock = threading.Lock()


def check_and_edit(item: dict) -> str:
    """Process one rollout. Returns "pair", "checked" (no pair needed or possible) or "error"."""
    idx = item["idx"]
    pair = None
    # A truncated or malformed answer is not a usable "rejected": skip it for good.
    if item["finish_reason"] != "length" and not item["stray_special_tokens"]:
        try:
            resp = client.messages.create(
                model=EDITOR_MODEL,
                max_tokens=2 * MAX_NEW_TOKENS,  # room for the whole answer as a JSON string
                system=[{"type": "text", "text": EDITOR_INSTRUCTIONS}],
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"DOCUMENT:\n{item['doc']}\n\n"
                            f"USER REQUEST:\n{item['req']}\n\n"
                            f"CANDIDATE RESPONSE:\n{item['base_answer']}"
                        ),
                    }
                ],
            )
            raw_text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
            data = parse_json_response(raw_text)
        except Exception as e:
            # Not marked as checked, so a re-run retries it.
            print(f"\nError on idx={idx}: {type(e).__name__}: {e}")
            return "error"

        if not data.get("grounded", True) and data.get("corrected_response"):
            chosen_text = data["corrected_response"].strip()
            rejected_text = item["base_answer"].strip()
            # Skip degenerate pairs (identical or empty)
            if chosen_text and chosen_text != rejected_text:
                pair = {
                    "idx": idx,
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": item["user_msg"]},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen_text}],
                    "rejected": [{"role": "assistant", "content": rejected_text}],
                }

    with write_lock:
        if pair:
            out_pairs.write(json.dumps(pair) + "\n")
            out_pairs.flush()
        out_prog.write(f"{idx}\n")
        out_prog.flush()
    return "pair" if pair else "checked"


todo = [item for item in rollouts if item["idx"] not in checked]
with open(PAIRS_FILE, "a") as out_pairs, open(PROGRESS_FILE, "a") as out_prog:
    with ThreadPoolExecutor(max_workers=EDITOR_WORKERS) as pool:
        outcomes = list(
            tqdm(pool.map(check_and_edit, todo), total=len(todo), desc=f"minimal edits ({EDITOR_MODEL})")
        )
pairs_added, errors = outcomes.count("pair"), outcomes.count("error")

total_pairs = sum(1 for _ in open(PAIRS_FILE)) if os.path.exists(PAIRS_FILE) else 0
print(f"\nDone. New pairs: {pairs_added} | errors (re-run to retry): {errors} | total in {PAIRS_FILE}: {total_pairs}")
