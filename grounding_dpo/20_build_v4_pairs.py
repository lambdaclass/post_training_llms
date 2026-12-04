"""Build the v4 DPO pairs: rank each prompt's attempts by groundedness and pair the best
attempt with the worst one.

Stages:

  screen   a judge labels every attempt sentence by sentence (the FACTS `json` judge prompt)
  select   per prompt: the attempt with the most flagged sentences, and a fully grounded
           attempt of similar length
  verify   the evaluation's judge (claude-opus-5) must confirm both: the chosen attempt is
           grounded and the rejected one is not

By default the screen judge is also claude-opus-5, so its labels already are the
verification. A cheaper screen judge can be set with SCREEN_JUDGE_MODEL_ID; then only the
two selected attempts go to claude-opus-5, and a pair is lost wherever the two judges disagree.

Usage:
  python 20_build_v4_pairs.py              # everything, through the Message Batches API
  python 20_build_v4_pairs.py --pilot 60   # first 60 train prompts with direct calls
Models: SCREEN_JUDGE_MODEL_ID and VERIFY_JUDGE_MODEL_ID, both claude-opus-5 by default.
Reads v4/prompts.jsonl and v4/attempts_base.jsonl. Writes v4/screen__<judge>.jsonl,
v4/verify__<judge>.jsonl when the two judges differ, and v4/pairs.jsonl (v4/pairs_pilot.jsonl
with --pilot).
"""
import json
import math
import os
import sys

import anthropic

from facts_judge import build_judge_prompt, judge_template, load_jsonl, parse_judgment, run_stage, stage_cost

SCREEN = os.environ.get("SCREEN_JUDGE_MODEL_ID", "claude-opus-5")
VERIFY = os.environ.get("VERIFY_JUDGE_MODEL_ID", "claude-opus-5")
DIR = "v4"
# The chosen attempt must have 0.75x to 1.33x the words of the rejected one.
MIN_LEN_RATIO, MAX_LEN_RATIO = 0.75, 1.33
pilot = int(sys.argv[sys.argv.index("--pilot") + 1]) if "--pilot" in sys.argv else 0

client = anthropic.Anthropic(max_retries=6)
template = judge_template()
prompts = load_jsonl(f"{DIR}/prompts.jsonl")
attempts = load_jsonl(f"{DIR}/attempts_base.jsonl")

train_ids = sorted(i for i in prompts if prompts[i]["split"] == "train")
if pilot:
    train_ids = train_ids[:pilot]

# Distinct, complete attempts of each prompt, as {attempt index: text}. Index 0 is the greedy answer.
distinct = {}
for i in train_ids:
    seen, kept = set(), {}
    for k, a in enumerate(attempts[i]["attempts"]):
        if a["response"] and a["finish_reason"] != "length" and a["response"] not in seen:
            seen.add(a["response"])
            kept[k] = a["response"]
    distinct[i] = kept


def judge_prompt(i: str, k: int) -> str:
    return build_judge_prompt(template, prompts[i]["user_request"], prompts[i]["document"], distinct[i][k])


# 1. Label every attempt with the screen judge.
screen_keys = [f"{i}-{k}" for i in train_ids for k in distinct[i]]
screen = run_stage(
    client,
    f"{DIR}/screen__{SCREEN}.jsonl",
    SCREEN,
    {f"{i}-{k}": judge_prompt(i, k) for i in train_ids for k in distinct[i]},
    parse_judgment,
    direct=bool(pilot),
)


# 2. Per prompt, pick the worst attempt and a grounded attempt of similar length.
def select(i: str):
    labels = {k: screen.get(f"{i}-{k}") for k in distinct[i]}
    words = {k: len(text.split()) for k, text in distinct[i].items()}
    good = [k for k, r in labels.items() if r and r["grounded"] is True]
    bad = sorted((k for k, r in labels.items() if r and r["grounded"] is False), key=lambda k: -len(labels[k]["flagged"]))
    for worst in bad:
        if not good:
            return None
        best = min(good, key=lambda k: abs(math.log(words[k] / words[worst])))
        if MIN_LEN_RATIO <= words[best] / words[worst] <= MAX_LEN_RATIO:
            return best, worst
    return None


mixed = 0
selected = {}
for i in train_ids:
    verdicts = {screen[f"{i}-{k}"]["grounded"] for k in distinct[i] if f"{i}-{k}" in screen}
    mixed += True in verdicts and False in verdicts
    pick = select(i)
    if pick:
        selected[i] = pick

# 3. Verify the two selected attempts with the evaluation's judge. If it also did the
#    screening, its labels are already the verification.
verify_keys = [f"{i}-{k}" for i, pick in selected.items() for k in pick]
if SCREEN == VERIFY:
    verify = screen
else:
    verify = run_stage(
        client,
        f"{DIR}/verify__{VERIFY}.jsonl",
        VERIFY,
        {f"{i}-{k}": judge_prompt(i, k) for i, pick in selected.items() for k in pick},
        parse_judgment,
        direct=bool(pilot),
    )

pairs, chosen_ok, rejected_ok = [], 0, 0
for i, (best, worst) in selected.items():
    v_best, v_worst = verify.get(f"{i}-{best}"), verify.get(f"{i}-{worst}")
    if not v_best or not v_worst:
        continue
    chosen_ok += v_best["grounded"] is True
    rejected_ok += v_worst["grounded"] is False
    if v_best["grounded"] is not True or v_worst["grounded"] is not False:
        continue
    chosen, rejected = distinct[i][best], distinct[i][worst]
    pairs.append(
        {
            "id": i,
            "source": prompts[i]["source"],
            "len_ratio": round(len(chosen.split()) / len(rejected.split()), 3),
            "chosen_is_greedy": best == 0,
            "rejected_is_greedy": worst == 0,
            "rejected_flagged_sentences": len(v_worst["flagged"]),
            "prompt": [{"role": "user", "content": prompts[i]["prompt"]}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        }
    )

pairs_file = f"{DIR}/pairs_pilot.jsonl" if pilot else f"{DIR}/pairs.jsonl"
with open(pairs_file, "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

judged = [screen[k] for k in screen_keys if k in screen]
print(f"\n=== v4 pairs ({'pilot' if pilot else 'full'}): screen {SCREEN}, verify {VERIFY} ===")
print(f"train prompts: {len(train_ids)} | distinct attempts judged: {len(judged)}")
print(f"attempts the screen calls not grounded: {sum(r['grounded'] is False for r in judged)} ({100 * sum(r['grounded'] is False for r in judged) / max(len(judged), 1):.0f}%) | no verdict: {sum(r['grounded'] is None for r in judged)}")
print(f"prompts with both grounded and ungrounded attempts: {mixed} ({100 * mixed / len(train_ids):.0f}%)")
print(f"prompts with a pair of similar length: {len(selected)}")
print(f"verify confirms the chosen attempt: {chosen_ok}/{len(selected)} | confirms the rejected attempt: {rejected_ok}/{len(selected)}")
print(f"pairs kept: {len(pairs)} ({100 * len(pairs) / len(train_ids):.0f}% of prompts) -> {pairs_file}")
if pairs:
    n = len(pairs)
    print(f"mean length ratio chosen/rejected: {sum(p['len_ratio'] for p in pairs) / n:.3f}")
    print(f"rejected is the greedy answer: {100 * sum(p['rejected_is_greedy'] for p in pairs) / n:.0f}% | chosen is the greedy answer: {100 * sum(p['chosen_is_greedy'] for p in pairs) / n:.0f}%")
    print("pairs by source:", {s: sum(p["source"] == s for p in pairs) for s in sorted({p["source"] for p in pairs})})
    print(f"chosen words: mean {sum(len(p['chosen'][0]['content'].split()) for p in pairs) / n:.0f}")

separate_verify = SCREEN != VERIFY
n_screen, usd_screen = stage_cost(screen, screen_keys, SCREEN, batch=not pilot)
n_verify, usd_verify = stage_cost(verify, verify_keys, VERIFY, batch=not pilot) if separate_verify else (0, 0.0)
print(f"\ncost of the calls used here: screen {n_screen} calls ${usd_screen:.2f} | verify {n_verify} calls ${usd_verify:.2f} | total ${usd_screen + usd_verify:.2f}")
if pilot:
    total_train = sum(p["split"] == "train" for p in prompts.values())
    scale = total_train / len(train_ids)
    _, batch_screen = stage_cost(screen, screen_keys, SCREEN, batch=True)
    _, batch_verify = stage_cost(verify, verify_keys, VERIFY, batch=True) if separate_verify else (0, 0.0)
    print(f"estimate for all {total_train} train prompts at batch rates: ${(batch_screen + batch_verify) * scale:.0f}, about {round(len(pairs) * scale)} pairs")
