"""Judge answer files against their documents and compare them (used on the dev prompts).

Same sentence-level judge prompt and verdict rule as the FACTS evaluation. All files go
through one batch; the first file is the baseline of the paired comparison.

Usage:
  python 22_judge_answers.py <prompts.jsonl> <answers.jsonl> [<answers.jsonl> ...]
  e.g. python 22_judge_answers.py v4/prompts.jsonl v4/dev/answers_base.jsonl v4/dev/answers_checkpoint-486.jsonl

The prompts file needs `document` and `user_request` (or `question`). Verdicts are kept in
judge__<judge>.jsonl next to the first answers file, so re-runs only pay for new answers.
Judge: JUDGE_MODEL_ID (default claude-opus-5).
"""
import os
import sys
from math import comb, sqrt

import anthropic

from facts_judge import BAD_LABELS, build_judge_prompt, cost_usd, judge_template, load_jsonl, parse_judgment, run_stage

JUDGE = os.environ.get("JUDGE_MODEL_ID", "claude-opus-5")
PROMPTS_FILE, ANSWER_FILES = sys.argv[1], sys.argv[2:]

prompts = load_jsonl(PROMPTS_FILE)
template = judge_template()
client = anthropic.Anthropic(max_retries=6)

answers = {os.path.basename(p)[: -len(".jsonl")]: load_jsonl(p) for p in ANSWER_FILES}
requests = {
    f"{name}--{i}": build_judge_prompt(
        template, prompts[i].get("user_request") or prompts[i]["question"], prompts[i]["document"], rec["response"]
    )
    for name, recs in answers.items()
    for i, rec in recs.items()
}
out_file = f"{os.path.dirname(ANSWER_FILES[0])}/judge__{JUDGE}.jsonl"
judged = run_stage(client, out_file, JUDGE, requests, parse_judgment)


def mcnemar_exact(fixed: int, broken: int) -> float:
    n, k = fixed + broken, min(fixed, broken)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


names = list(answers)
base = names[0]
print(f"\nJudge: {JUDGE}\n")
print("| Answers | Grounded | Unsupported sentences | Avg. words | vs. baseline: fixed / broken | Difference | McNemar p |")
print("|---|---|---|---|---|---|---|")
for name in names:
    recs = {i: judged[f"{name}--{i}"] for i in answers[name] if f"{name}--{i}" in judged}
    verdicts = {i: r["grounded"] for i, r in recs.items() if r["grounded"] is not None}
    k, n = sum(verdicts.values()), len(verdicts)
    labels = [label for r in recs.values() for label in r["labels"]]
    bad = 100 * sum(label in BAD_LABELS for label in labels) / max(len(labels), 1)
    words = sum(len(a["response"].split()) for a in answers[name].values()) / len(answers[name])
    paired = "| | |"
    if name != base:
        common = [
            i
            for i in verdicts
            if judged.get(f"{base}--{i}") and judged[f"{base}--{i}"]["grounded"] is not None
        ]
        fixed = sum(not judged[f"{base}--{i}"]["grounded"] and verdicts[i] for i in common)
        broken = sum(judged[f"{base}--{i}"]["grounded"] and not verdicts[i] for i in common)
        m = len(common)
        diff = 100 * (fixed - broken) / m
        se = 100 * sqrt(fixed + broken - (fixed - broken) ** 2 / m) / m
        paired = f"{fixed} / {broken} | {diff:+.1f} (95% CI {diff - 1.96 * se:+.1f} to {diff + 1.96 * se:+.1f}) | {mcnemar_exact(fixed, broken):.2g} |"
    print(f"| {name} | {k}/{n} ({100 * k / n:.1f}%) | {bad:.1f}% | {words:.0f} | {paired}")

used = [judged[k] for k in requests if k in judged]
print(f"\n{len(used)} judgments, ${cost_usd(JUDGE, sum(r['input_tokens'] for r in used), sum(r['output_tokens'] for r in used), True):.2f} at batch rates")
