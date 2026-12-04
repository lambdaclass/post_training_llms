"""Summarize FACTS Grounding results for one or more models.

Usage:
  python 12_facts_report.py base dpo_v1 dpo_v2

The first name is the baseline for the paired comparison. Reads the files written
by 10_gen_facts_full.py and 11_judge_facts.py, prints two markdown tables and
writes facts_full/summary__<judge>.json.
"""
import json
import os
import sys
from math import comb, sqrt

JUDGE = os.environ.get("JUDGE_MODEL_ID", "claude-opus-5")
OUT_DIR = "facts_full"
BAD_LABELS = {"unsupported", "contradictory"}
names = sys.argv[1:]


def load(path: str) -> dict:
    with open(path) as f:
        return {r["idx"]: r for r in map(json.loads, f)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (center - half), 100 * (center + half)


def mcnemar_exact(fixed: int, broken: int) -> float:
    n, k = fixed + broken, min(fixed, broken)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


preds = {n: load(f"{OUT_DIR}/preds_{n}.jsonl") for n in names}
judged = {n: load(f"{OUT_DIR}/judge_{n}__{JUDGE}.jsonl") for n in names}
summary = {"judge": JUDGE, "models": {}, "paired_vs": names[0], "paired": {}}

print(f"Judge: {JUDGE}\n")
print("| Model | Grounded | 95% CI | No verdict | Unsupported sentences | Avg. words | Hit token cap |")
print("|---|---|---|---|---|---|---|")
for n in names:
    recs = judged[n]
    verdicts = {i: r["grounded"] for i, r in recs.items() if r["grounded"] is not None}
    k, total = sum(verdicts.values()), len(verdicts)
    lo, hi = wilson(k, total)
    labels = [label for r in recs.values() for label in r["labels"]]
    bad_share = 100 * sum(label in BAD_LABELS for label in labels) / len(labels)
    words = sum(len(p["response"].split()) for p in preds[n].values()) / len(preds[n])
    capped = sum(p["finish_reason"] == "length" for p in preds[n].values())
    no_verdict = len(preds[n]) - total
    print(f"| {n} | {k}/{total} ({100 * k / total:.1f}%) | {lo:.1f}–{hi:.1f} | {no_verdict} | {bad_share:.1f}% | {words:.0f} | {capped} |")
    summary["models"][n] = {
        "grounded": k,
        "with_verdict": total,
        "grounded_pct": round(100 * k / total, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "no_verdict": no_verdict,
        "unsupported_sentence_pct": round(bad_share, 2),
        "avg_words": round(words, 1),
        "hit_token_cap": capped,
    }

base = names[0]
if len(names) > 1:
    print(f"\nPaired against `{base}` (questions where both have a verdict):\n")
    print("| Model | Questions | Fixed | Broken | Difference (points) | 95% CI | McNemar p |")
    print("|---|---|---|---|---|---|---|")
for n in names[1:]:
    common = [
        i
        for i in judged[base]
        if i in judged[n] and judged[base][i]["grounded"] is not None and judged[n][i]["grounded"] is not None
    ]
    fixed = sum(not judged[base][i]["grounded"] and judged[n][i]["grounded"] for i in common)
    broken = sum(judged[base][i]["grounded"] and not judged[n][i]["grounded"] for i in common)
    m = len(common)
    diff = 100 * (fixed - broken) / m
    se = 100 * sqrt(fixed + broken - (fixed - broken) ** 2 / m) / m
    p = mcnemar_exact(fixed, broken)
    print(f"| {n} | {m} | {fixed} | {broken} | {diff:+.1f} | {diff - 1.96 * se:+.1f} to {diff + 1.96 * se:+.1f} | {p:.2g} |")
    summary["paired"][n] = {
        "questions": m,
        "fixed": fixed,
        "broken": broken,
        "diff_points": round(diff, 2),
        "ci95": [round(diff - 1.96 * se, 2), round(diff + 1.96 * se, 2)],
        "mcnemar_p": p,
    }

with open(f"{OUT_DIR}/summary__{JUDGE}.json", "w") as f:
    json.dump(summary, f, indent=2)
