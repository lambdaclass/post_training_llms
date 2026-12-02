"""Build the v3 DPO pairs: judge the base answers sentence by sentence, fix only the
flagged sentences, verify the fix, and keep length-matched pairs.

Three differences from v2 (06_gen_dpo_v2.py):
  1. The labels use the same sentence-level standard as the evaluation (the FACTS `json`
     judge prompt), so training targets exactly what is measured.
  2. Every corrected answer is judged again and kept only if it is fully grounded.
  3. The corrected answer must be close in length to the original (0.75x to 1.33x, mean
     ratio about 1.0), so the model is not taught that shorter is better.

Stages, each resumable and each keeping its results in v3/ (file names end in __<label judge>):
  judge    labels_base      sentence labels for every base answer (train and dev)
  edit     edits            rewrite of each train answer that has a flagged sentence
  rejudge  labels_edited    sentence labels for every rewrite
  pairs    pairs            the DPO dataset

Usage:
  python 16_build_v3_pairs.py              # everything, through the Message Batches API
  python 16_build_v3_pairs.py --pilot 60   # first 60 train prompts with direct calls:
                                           # checks the chain and estimates yield and cost
Models: LABEL_JUDGE_MODEL_ID and EDITOR_MODEL_ID, both claude-sonnet-5-5 by default. Sonnet was chosen
as the label judge with 13_judge_agreement.py: it caught every answer the reference judge
(claude-opus-5) called not grounded, and is stricter than the reference on the rest.
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic

from facts_judge import BAD_LABELS, build_judge_prompt, call_direct, cost_usd, judge_template, message_text, parse_sentences, run_batch, verdict

JUDGE = os.environ.get("LABEL_JUDGE_MODEL_ID", "claude-sonnet-5-5")
EDITOR = os.environ.get("EDITOR_MODEL_ID", "claude-sonnet-5-5")
DIR = "v3"
# Keep a pair only if the rewrite has 0.75x to 1.33x the words of the original. In the pilot,
# a +-10% window dropped half of the verified rewrites (short answers change by more than 10%
# with a single fix), while this symmetric window kept most of them with a mean ratio of 1.00.
MIN_LEN_RATIO, MAX_LEN_RATIO = 0.75, 1.33
pilot = int(sys.argv[sys.argv.index("--pilot") + 1]) if "--pilot" in sys.argv else 0

EDITOR_PROMPT = """You are editing an answer so that every sentence in it is supported by a document.

The rewritten answers are used to teach a model to answer without unsupported claims, so a rewrite that still contains an unsupported claim is worse than no rewrite.

Below are a document, a user request, an answer to that request, and the sentences of the answer that a strict fact-checker flagged, with the reason for each flag. A flagged sentence makes a claim that the document does not state or that the document contradicts.

Rewrite the answer with the smallest changes that fix every flagged sentence:

1. If the document says something on that point, replace the flagged claim with what the document actually says.
2. If the document says nothing on that point, remove the claim. If that leaves the answer noticeably shorter, you may add a sentence that is relevant to the request and states only what the document explicitly says.
3. Never use outside knowledge, inferences, opinions, advice or summarizing comments that the document does not state itself.
4. Keep every other sentence, and the structure, formatting and tone, exactly as they are.
5. Keep the length close to the original when the document has enough relevant content to do so. Never pad.
6. Do not mention the editing, the fact-checker or these instructions.

<document>
{document}
</document>

<user_request>
{question}
</user_request>

<answer>
{answer}
</answer>

<flagged_sentences>
{flags}
</flagged_sentences>

Return the complete rewritten answer inside <rewritten_answer> tags and nothing else."""


def load(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, f)}


def fill(template: str, **fields) -> str:
    return re.sub(r"\{(" + "|".join(fields) + r")\}", lambda m: fields[m.group(1)], template)


def run_stage(name: str, model: str, prompts: dict, parse) -> dict:
    """Send every prompt not yet in v3/<name>__<judge>.jsonl to `model`; return all records by id."""
    out_file = f"{DIR}/{name}__{JUDGE}.jsonl"
    records = load(out_file)
    todo = {i: p for i, p in prompts.items() if i not in records}
    print(f"\n[{name}] {len(prompts)} wanted, {len(todo)} to run with {model}", flush=True)
    if todo:
        if pilot:

            def safe_call(prompt):
                try:
                    return call_direct(client, model, prompt)
                except anthropic.APIError as e:
                    print(f"[{name}] call failed: {type(e).__name__}", flush=True)
                    return None

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = dict(zip(todo, pool.map(safe_call, todo.values())))
            messages = {i: msg for i, msg in results.items() if msg is not None}
        else:
            messages = run_batch(client, model, todo, f"{DIR}/batch_{name}__{JUDGE}.json")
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
    used = [records[i] for i in prompts if i in records]
    tokens_in, tokens_out = sum(r["input_tokens"] for r in used), sum(r["output_tokens"] for r in used)
    stage_costs[name] = (model, len(used), tokens_in, tokens_out)
    print(f"[{name}] {len(used)}/{len(prompts)} done | {tokens_in / max(len(used), 1):.0f} tokens in and {tokens_out / max(len(used), 1):.0f} out per call", flush=True)
    return records


def parse_judgment(msg) -> dict:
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


def parse_edit(msg) -> dict:
    m = re.search(r"<rewritten_answer>(.*?)</rewritten_answer>", message_text(msg), re.S)
    return {"edited": m.group(1).strip() if m else None}


client = anthropic.Anthropic(max_retries=6)
template = judge_template()
stage_costs = {}

with open(f"{DIR}/prompts.jsonl") as f:
    prompts = {r["id"]: r for r in map(json.loads, f)}
answers = load(f"{DIR}/answers_base.jsonl")
ids = sorted(prompts)
if pilot:
    ids = [i for i in ids if prompts[i]["split"] == "train"][:pilot]
train_ids = [i for i in ids if prompts[i]["split"] == "train"]

# 1. Sentence labels for the base answers.
base_labels = run_stage(
    "labels_base",
    JUDGE,
    {i: build_judge_prompt(template, prompts[i]["question"], prompts[i]["document"], answers[i]["response"]) for i in ids},
    parse_judgment,
)

# 2. Rewrite the train answers that have at least one flagged sentence.
#    Answers cut off by the token cap are skipped: they end mid-sentence.
to_edit = [
    i
    for i in train_ids
    if i in base_labels and base_labels[i]["grounded"] is False and answers[i]["finish_reason"] != "length"
]
edits = run_stage(
    "edits",
    EDITOR,
    {
        i: fill(
            EDITOR_PROMPT,
            document=prompts[i]["document"],
            question=prompts[i]["question"],
            answer=answers[i]["response"],
            flags="\n".join(f"- [{s['label']}] {s['sentence']}\n  Reason: {s['rationale']}" for s in base_labels[i]["flagged"]),
        )
        for i in to_edit
    },
    parse_edit,
)

# 3. Judge every rewrite with the same standard.
to_rejudge = [i for i in to_edit if i in edits and edits[i]["edited"] and edits[i]["edited"] != answers[i]["response"]]
edited_labels = run_stage(
    "labels_edited",
    JUDGE,
    {i: build_judge_prompt(template, prompts[i]["question"], prompts[i]["document"], edits[i]["edited"]) for i in to_rejudge},
    parse_judgment,
)

# 4. Keep a pair only if the rewrite is fully grounded and close in length to the original.
pairs, ratios, verified = [], [], 0
for i in to_rejudge:
    if i not in edited_labels or edited_labels[i]["grounded"] is not True:
        continue
    verified += 1
    original, edited = answers[i]["response"], edits[i]["edited"]
    ratio = len(edited.split()) / max(len(original.split()), 1)
    ratios.append(ratio)
    if not MIN_LEN_RATIO <= ratio <= MAX_LEN_RATIO:
        continue
    pairs.append(
        {
            "id": i,
            "source": prompts[i]["source"],
            "len_ratio": round(ratio, 3),
            "prompt": [{"role": "user", "content": prompts[i]["prompt"]}],
            "chosen": [{"role": "assistant", "content": edited}],
            "rejected": [{"role": "assistant", "content": original}],
        }
    )

pairs_file = f"{DIR}/pairs_pilot__{JUDGE}.jsonl" if pilot else f"{DIR}/pairs__{JUDGE}.jsonl"
with open(pairs_file, "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

judged = [i for i in train_ids if i in base_labels]
flagged = [i for i in judged if base_labels[i]["grounded"] is False]
print(f"\n=== v3 pairs ({'pilot' if pilot else 'full'}), label judge {JUDGE}, editor {EDITOR} ===")
print(f"train answers judged: {len(judged)} | no verdict: {sum(base_labels[i]['grounded'] is None for i in judged)}")
print(f"with a flagged sentence: {len(flagged)} ({100 * len(flagged) / max(len(judged), 1):.0f}%)")
print(f"rewritten: {len(to_rejudge)} | rewrite verified grounded: {verified} ({100 * verified / max(len(to_rejudge), 1):.0f}%)")
if ratios:
    ratios.sort()
    print(f"length ratio of verified rewrites: median {ratios[len(ratios) // 2]:.2f}, mean {sum(ratios) / len(ratios):.2f}")
print(f"pairs kept (length ratio {MIN_LEN_RATIO}-{MAX_LEN_RATIO}): {len(pairs)} -> {pairs_file}")
if pairs:
    print(f"mean length ratio of kept pairs: {sum(p['len_ratio'] for p in pairs) / len(pairs):.3f}")
    by_source = {}
    for p in pairs:
        by_source[p["source"]] = by_source.get(p["source"], 0) + 1
    print("pairs by source:", dict(sorted(by_source.items(), key=lambda kv: -kv[1])))

total = 0.0
print("\ncost of the calls used here:")
for name, (model, n, tokens_in, tokens_out) in stage_costs.items():
    c = cost_usd(model, tokens_in, tokens_out, batch=not pilot)
    total += c
    print(f"  {name}: {n} calls to {model}, ${c:.2f}")
print(f"  total: ${total:.2f}")
if pilot and train_ids:
    scale = len(prompts) / len(train_ids)
    full = sum(cost_usd(model, tokens_in * scale, tokens_out * scale, batch=True) for model, _, tokens_in, tokens_out in stage_costs.values())
    print(f"estimate for all {len(prompts)} prompts at batch rates: ${full:.0f}, about {round(len(pairs) * scale)} pairs")
