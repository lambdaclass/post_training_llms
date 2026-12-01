# Reducing grounding hallucinations in Qwen3-8B with DPO

This folder holds the experiments for making **Qwen3-8B** stick to the context it is given: answer only from the document and avoid unsupported claims. We fine-tuned it with **DPO** and evaluated on **FACTS Grounding**, with Claude as the judge.

We tried two ways of building the preference pairs:

| Variant | How preference pairs are built | Result on FACTS Grounding (100 Qs) |
|---|---|---|
| **v1: probe-guided DPO** | A linear probe on the model's own hidden states scores sampled answers for hallucination risk. Each pair is (lowest-risk answer, highest-risk answer). | **No effect.** Grounding 52% → 52% |
| **v2: minimal-edit DPO** | Claude checks the base model's own answer and, if it is not grounded, makes the minimum edit that removes the unsupported claims. Each pair is (edited answer, original answer). | **Grounding 52% → 68%** (p ≈ 0.004). Final score 49% → 59% |

All numbers come from a single run on the first 100 public FACTS Grounding examples, with `claude-opus-5-5` as the only judge. Read the [caveats](#caveats) before quoting them.

---

## Approach

### v1: probe-guided DPO (`01`–`04`)

**Idea.** If a model's internal activations carry a "this is a hallucination" signal, a cheap linear probe can read it. We use that probe as a reward model to rank the model's own samples, then run DPO to prefer the low-risk ones. No external labeler is needed after the probe is trained.

1. **Train a hallucination probe** (`01_train_probe.py`).
   - **Data:** RAGTruth (`wandb/RAGTruth-processed`), formatted as context + question → response. The label is 1 if the response has any annotated hallucination span.
   - **Features:** the mean of the layer-24 hidden states of Qwen3-8B (4096-d) over the response tokens only. The model reads the response in a single forward pass and generates nothing.
   - **Probe:** `StandardScaler` followed by `LogisticRegression(C=0.1, class_weight="balanced")`, trained on 4,000 train rows (1,250 positive) and tested on 1,000 test rows (266 positive).
   - **Result:** test AUROC **0.736**, accuracy 0.744, F1 0.513 (at a 0.5 threshold). Train AUROC is 1.000, so the probe overfits heavily.

2. **Sample on-policy responses** (`02_generate.py`).
   - 1,500 CNN/DailyMail summarization prompts and 1,500 MS MARCO passage-QA prompts, each telling the model to use only the provided text.
   - 5 samples per prompt with vLLM (T=0.7, top-p 0.9, up to 512 tokens), giving 15,000 responses.

3. **Score and pair** (`03_score_pairs.py`).
   - The probe scores every response.
   - For each prompt we keep the pair with the largest risk gap, as long as the gap is ≥ 0.05 and the two lengths differ by ≤ 15%. The length filter keeps DPO from learning "shorter is better".
   - **Result:** 1,342 pairs (759 CNN, 583 MS MARCO), with a mean risk gap of 0.38 (median 0.31).

4. **DPO** (`04_train_dpo.py`).
   - LoRA with r=16, α=32, on all linear layers.
   - β=0.1, learning rate 5e-6 with a cosine schedule, effective batch 16, 1 epoch (~84 steps), max length 2,560.
   - The LoRA was merged into `qwen3-8b-dpo-merged`.

### Evaluation protocol (`05*`, `08`, `09`)

**Benchmark.** We used `google/FACTS-grounding-public`. Each example is a long document, a user request, and a system instruction to answer only from the document. The final protocol uses the first 100 examples, whose documents have a median of 1.4k tokens and a maximum of 20.7k. Nothing is truncated.

**Generation.**
- vLLM with greedy decoding, up to 1,024 tokens, Qwen3 thinking disabled.
- The FACTS-style system prompt: *"In your answer, refer only to the context document. Do not employ any outside knowledge."*

**Grounding judge** (`05d_judge_claude_v2.py`, `08_eval_dpo_v2.py`).
- Claude Opus decides whether every factual claim in the response is supported by the document. It ignores purely structural text such as headers and formatting.
- The output is a binary `{"grounded": true|false}`.

**Eligibility judge** (`09_eval_eligibility.py`).
- Claude Opus decides whether the response actually addresses the request: not an unnecessary refusal, and not empty or evasive.

**Final score.** The share of questions that are both eligible and grounded. This mirrors the FACTS rule that ineligible answers do not count.

**How the protocol evolved:**

| Script | What it did |
|---|---|
| `05_eval_opus.py` | First version: 300 questions, no system prompt, and a strict "every sentence" judge. |
| `05b_judge_only.py` | Re-judged the predictions from `05_eval_opus.py` with a larger `max_tokens` for the judge. |
| `05_eval_v2.py` | Switched to the final protocol above (system prompt, claims-level judge, 100 questions). |
| `05c_judge_local.py` | Tried Qwen3-14B with thinking enabled as a local, free judge. |
| `05d_judge_claude_v2.py` | Final Claude judge for base vs. v1, saving results incrementally (the script can resume). |

The scores from `05_eval_opus.py`, `05b` and `05c` were only printed to the console and were not saved. Only the predictions from that run are kept (`eval_base.json`, `eval_dpo.json`).

### v2: minimal-edit DPO (`06`–`09`)

**Idea.** Make each pair differ only in the hallucinated content. The rejected answer is exactly what the base model produced. The chosen answer is the same text with only the unsupported claims removed or fixed. Because everything else is identical, the DPO gradient concentrates on the tokens that are actually wrong. Style, length and structure stay roughly constant.

1. **Generate on-policy answers on unseen documents** (`06_gen_dpo_v2.py`, part 1).
   - **Documents:** 800 from GovReport (`ccdv/govreport-summarization`, train). We used this set so we never trained on FACTS. Each was truncated to 6,500 tokens.
   - **Requests:** each document gets one of 5 generic long-form requests, in rotation: comprehensive summary, risks and how they are addressed, executive brief, key entities and their roles, causes/evidence/impacts.
   - **Generation:** the base model answers greedily (up to 768 tokens) with the same system prompt used in the eval.

2. **Judge and minimally edit with Claude** (`06_gen_dpo_v2.py`, part 2). Claude Sonnet (`claude-sonnet-5-5` by default) receives the document, the request and the answer in a single call. It returns either `{"grounded": true}`, or `{"grounded": false, "corrected_response": ...}` with the minimum edit that makes every claim supported.
   - **Coverage:** 617 of the 800 documents were processed. The other 183 raised an error, either from the API or because the JSON could not be parsed. The script logs and skips those.
   - **Flagged:** 530 of the 617 answers (86%) were flagged as not fully grounded, giving **530 pairs**. Each prompt has exactly one pair, with no duplicates.
   - **Edits really are minimal:** word-level similarity between rejected and chosen averages 0.93 (median 0.95). The chosen answers are 7.5% shorter on average (449 vs. 486 words).

3. **DPO** (`07_train_dpo_v2.py`).
   - LoRA with r=32, α=64, on the q/k/v/o and gate/up/down projections.
   - β=0.05, learning rate 1e-5 with a cosine schedule, effective batch 16, 2 epochs (~66 steps), max length 8,192.
   - The LoRA was merged into `qwen3_8b_dpo_v2_merged`.

4. **Evaluate** (`08_eval_dpo_v2.py`, `09_eval_eligibility.py`). Same protocol and judge prompt as the base model. `08` also compares each question against the base model's verdicts.

---

## Results

### FACTS Grounding (public, first 100 examples, judge `claude-opus-5-5`)

| Model | Grounding | Eligibility | **Final (eligible ∧ grounded)** | Avg. answer length |
|---|---|---|---|---|
| Qwen3-8B base | 52% | 88% | **49%** | 195 words |
| + DPO v1 (probe-guided) | 52% | not run | not run | 188 words |
| + DPO v2 (minimal-edit) | **68%** | 83% | **59%** | 151 words |

### Paired comparison against the base model

Same 100 questions, exact McNemar test.

| Comparison | Base ✗ → model ✓ (fixed) | Base ✓ → model ✗ (broken) | p-value |
|---|---|---|---|
| v1, grounding | 7 | 7 | 1.00 |
| v2, grounding | 22 | 6 | **0.004** |
| v2, final score | 20 | 10 | 0.10 |

For v2 grounding, 46 questions are right for both models and 26 are wrong for both.

### Takeaways

- **v1 did not move grounding at all.** It fixed exactly as many answers as it broke. A likely contributor is the probe itself: a test AUROC of 0.74 with a train AUROC of 1.00 is a weak, overfit reward signal. It was also trained on RAGTruth and then applied to CNN/MS MARCO samples. Pairs chosen by its score probably differ in many ways besides groundedness. These explanations are hypotheses we did not test.
- **v2 gives a clear, significant gain in grounding** (+16 points), from only 530 pairs and ~66 optimizer steps.
- **Part of the v2 gain comes from saying less.** v2 answers are ~23% shorter, and eligibility drops 5 points. The final score still improves by 10 points, but that difference is not significant at n=100.

### Caveats

- **Small sample, one judge:** 100 questions, one run, one judge. Expect several points of noise.
- **Judge and editor are both Claude.** Claude Sonnet wrote the v2 training targets with a prompt very similar to the Opus judge's. Some of the gain may be the model learning to satisfy Claude's own idea of "grounded".
- **Not comparable to the public leaderboard.** The official FACTS Grounding benchmark aggregates several judge models with its own judge prompts.
- **v1 has no eligibility or final score**, because `09` only evaluated v2.
- **No hyperparameter search, no validation split, a single seed.**

---

## Reproducing

We ran everything on one **NVIDIA A100 PCIe 40 GB** (Vast.ai PyTorch image), with Python 3.12.

```bash
cd grounding_dpo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=...              # needed by 05*, 06, 08, 09
export OPUS_MODEL_ID=claude-opus-5-5       # judge (default)
export EDITOR_MODEL_ID=claude-sonnet-5-5   # v2 editor (default)
```

The scripts read and write files in the current directory, so run them from this folder (`grounding_dpo/`), in order:

```bash
# v1
python 01_train_probe.py      # → probe.joblib, X_*/y_*.npy
python 02_generate.py         # → rollouts.jsonl
python 03_score_pairs.py      # → dpo_pairs.jsonl
python 04_train_dpo.py        # → qwen3-8b-dpo-merged/

# Evaluation of base vs. v1 (final protocol)
python 05_eval_v2.py          # → eval_base_v2.json, eval_dpo_v2.json
python 05d_judge_claude_v2.py # → judge_results_v2.jsonl

# v2
python 06_gen_dpo_v2.py       # → dpo_v2_rollouts.json, dpo_v2_minimal_pairs.jsonl
python 07_train_dpo_v2.py     # → qwen3_8b_dpo_v2_merged/
python 08_eval_dpo_v2.py      # → eval_dpo_v2_minimal.json, judge_results_dpo_v2_minimal.jsonl
python 09_eval_eligibility.py # → eligibility_results_v2.jsonl
```

**Cached outputs.**
- `05d`, `06`, `08` and `09` resume: they skip indices already present in their results files.
- The generation steps skip work when their prediction file already exists.
- This folder ships those files, so the eval scripts will just re-print the results above. Delete the corresponding outputs to recompute.

**Memory.** vLLM is configured with `gpu_memory_utilization=0.92`, so only one model fits in memory at a time. The scripts free the GPU between the base and DPO generation runs.

---

## Contents

| Path | What it is |
|---|---|
| `01_…py` – `09_…py` | Pipeline scripts, exactly as run. Some comments and log messages are in Spanish. |
| `probe.joblib` | The trained layer-24 probe (`{"probe": sklearn pipeline, "layer": 24}`). |
| `eval_base.json`, `eval_dpo.json` | FACTS predictions from the first protocol (300 questions): base and v1. |
| `eval_base_v2.json`, `eval_dpo_v2.json`, `eval_dpo_v2_minimal.json` | FACTS predictions from the final protocol (100 questions): base, v1 and v2. |
| `judge_results_v2.jsonl` | Opus grounding verdicts for base and v1. |
| `judge_results_dpo_v2_minimal.jsonl` | Opus grounding verdicts for v2. |
| `eligibility_results_v2.jsonl` | Opus eligibility verdicts for base and v2. |
| `dpo_v2_checked_ids.txt` | GovReport indices that `06` processed (its resume log). |

**Left out because of size** (see `.gitignore`). These are the probe features (`X_*.npy`, `y_*.npy`, ~82 MB), the v1 rollouts and pairs (`rollouts.jsonl` 23 MB, `dpo_pairs.jsonl` 7.7 MB), the v2 rollouts and pairs (`dpo_v2_rollouts.json` 53 MB, `dpo_v2_minimal_pairs.jsonl` 20 MB), and the merged models (16 GB each).

## Trained models

The merged bf16 checkpoints are not stored in git:
- `qwen3-8b-dpo-merged`: v1, probe-guided.
- `qwen3_8b_dpo_v2_merged`: v2, minimal-edit.

Each loads directly with `transformers` or vLLM, using the Qwen3-8B tokenizer and chat template. Download links will be added here once they are uploaded.
