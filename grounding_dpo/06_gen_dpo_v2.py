"""Build the v2 DPO pairs: the base model's own answer, and a minimally edited version of it
with the unsupported claims removed.

  1. Qwen3-8B answers one request about each of N_DOCS GovReport documents (greedy, five
     request templates in rotation).
  2. A Claude editor checks each answer and, if it is not fully grounded, returns the
     smallest edit that makes it so.
  3. Each pair is the edited answer (`chosen`) and the original answer (`rejected`).

Usage: python 06_gen_dpo_v2.py   # needs the GPU and ANTHROPIC_API_KEY
Editor: EDITOR_MODEL_ID (default claude-sonnet-5-5).
Writes dpo_v2_rollouts.json (the answers; reused if it exists), dpo_v2_minimal_pairs.jsonl
and dpo_v2_checked_ids.txt (the documents already checked; a re-run skips them).
"""
import os
import gc
import re
import json
import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import anthropic

BASE_MODEL = "Qwen/Qwen3-8B"
EDITOR_MODEL = os.environ.get("EDITOR_MODEL_ID", "claude-sonnet-5-5")
N_DOCS = 800          # With the Base failing ~45% of the time, yields ~350-400 high-signal minimal pairs
MAX_DOC_TOKENS = 6500 # Leaves headroom to train DPO with max_length=8192 on an A100 40GB

ROLLOUTS_FILE = "dpo_v2_rollouts.json"
PAIRS_FILE = "dpo_v2_minimal_pairs.jsonl"
PROGRESS_FILE = "dpo_v2_checked_ids.txt"

SYSTEM_PROMPT = "In your answer, refer only to the context document. Do not employ any outside knowledge."

REQUEST_TEMPLATES = [
    "Provide a comprehensive summary of the key findings, issues, and conclusions in this document.",
    "List the main challenges or risks described in the document and explain how they are addressed.",
    "Write a structured executive brief covering the background, main analysis, and recommendations from the document.",
    "Identify the primary entities, policies, or programs mentioned in the document and summarize their roles and outcomes.",
    "Explain the causes, evidence, and projected impacts discussed in the document using clear bullet points.",
]

# 1. Load long documents (GovReport)
ds = load_dataset("ccdv/govreport-summarization", split=f"train[:{N_DOCS}]")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# 2. Generate 1 on-policy answer per document with Qwen3-8B Base
if os.path.exists(ROLLOUTS_FILE):
    print(f"Loading existing rollouts from {ROLLOUTS_FILE}...")
    with open(ROLLOUTS_FILE) as f:
        rollouts = json.load(f)
else:
    prompts = []
    rollout_meta = []
    for i, row in enumerate(ds):
        doc_ids = tokenizer.encode(row["report"], add_special_tokens=False)[:MAX_DOC_TOKENS]
        doc_text = tokenizer.decode(doc_ids, skip_special_tokens=True)
        req = REQUEST_TEMPLATES[i % len(REQUEST_TEMPLATES)]
        user_msg = f"Context document:\n{doc_text}\n\nUser request:\n{req}"
        chat_prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(chat_prompt)
        rollout_meta.append({"idx": i, "doc": doc_text, "req": req, "user_msg": user_msg})

    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.92,
    )
    params = SamplingParams(temperature=0.0, max_tokens=768)
    outputs = llm.generate(prompts, params)

    rollouts = []
    for meta, out in zip(rollout_meta, outputs):
        meta["base_answer"] = out.outputs[0].text.strip()
        rollouts.append(meta)

    with open(ROLLOUTS_FILE, "w") as f:
        json.dump(rollouts, f)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

# 3. Judge + minimal edit in a single Claude call (with incremental saving)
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

pairs_added = 0
with open(PAIRS_FILE, "a") as out_pairs, open(PROGRESS_FILE, "a") as out_prog:
    for item in tqdm(rollouts, desc=f"Generating minimal pairs ({EDITOR_MODEL})"):
        idx = item["idx"]
        if idx in checked:
            continue

        try:
            resp = client.messages.create(
                model=EDITOR_MODEL,
                max_tokens=2048,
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
            raw_text = "".join(
                b.text for b in resp.content if getattr(b, "type", None) == "text"
            ).strip()
            data = parse_json_response(raw_text)

            if not data.get("grounded", True) and data.get("corrected_response"):
                chosen_text = data["corrected_response"].strip()
                rejected_text = item["base_answer"].strip()
                # Skip degenerate pairs (identical or empty)
                if chosen_text and chosen_text != rejected_text:
                    pair = {
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": item["user_msg"]},
                        ],
                        "chosen": [{"role": "assistant", "content": chosen_text}],
                        "rejected": [{"role": "assistant", "content": rejected_text}],
                    }
                    out_pairs.write(json.dumps(pair) + "\n")
                    out_pairs.flush()
                    pairs_added += 1

            out_prog.write(f"{idx}\n")
            out_prog.flush()
            checked.add(idx)

        except Exception as e:
            print(f"\nError at idx={idx}: {e}")
            continue

total_pairs = sum(1 for _ in open(PAIRS_FILE)) if os.path.exists(PAIRS_FILE) else 0
print(f"\nDone. New pairs added: {pairs_added} | Total in {PAIRS_FILE}: {total_pairs}")

