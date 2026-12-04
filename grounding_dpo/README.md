# Reducing grounding hallucinations in Qwen3-8B with DPO

This folder holds the experiments for making **Qwen3-8B** stick to the context it is given: answer only from the document and avoid unsupported claims. We fine-tuned it with **DPO** and evaluated on **FACTS Grounding**, with Claude as the judge.

We tried three ways of building the preference pairs:

| Variant | How preference pairs are built | Result on FACTS Grounding |
|---|---|---|
| **v1: probe-guided DPO** | A linear probe on the model's own hidden states scores sampled answers for hallucination risk. Each pair is (lowest-risk answer, highest-risk answer). | **No effect** on the first 100 questions (earlier protocol). The model barely changed, so this says little about the idea. |
| **v2: minimal-edit DPO** | Claude checks the base model's own answer and, if it is not grounded, makes the minimum edit that removes the unsupported claims. Each pair is (edited answer, original answer). | **Grounding 40.0% → 49.0%** on all 860 questions (p < 0.001). Most of the gain comes from shorter answers. |
| **v4: judge-ranked samples** | The model answers each news or web prompt five times and a judge labels every answer sentence by sentence. Each pair is (a fully grounded answer, the answer with the most unsupported sentences). | **Grounding 40.0% → 60.9%** on all 860 questions (p < 0.001), with the LoRA adapter applied at run time. The gain holds where the answers are not shorter. The same adapter merged into the weights scores 55.9%. |

v3, a variant of v2 with verified, length-matched edits on prompts that look like the test, was only piloted.

**Merging a LoRA adapter into bf16 weights rounds away most of the trained update** ([details](#the-bf16-merge-loses-most-of-the-update-24)). v1 and v2 were only evaluated as merged models, so their numbers describe models that carry part of their training. General ability is unchanged by v4: MMLU and GSM8K scores match the base model's.

The headline numbers use the full public set and the benchmark's own sentence-level judge prompt, with `claude-opus-5` as the only judge. Read the [caveats](#caveats) before quoting any of this.

**Inspiration.** This work was inspired by [Latent's post-training benchmarks](https://runlatent.ai/blog/post-training-benchmarks), which report a large grounding gain for the same base model. v4 builds on the general idea described there, training the model on its own ranked answers, and the evaluation uses the same setup so that our numbers can be read next to published ones. The pipelines are our own: this is not a reproduction of their method or their results.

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

### Full-set evaluation (`10`–`12`)

The protocol above uses our own judge prompt and 100 questions, so its numbers cannot be compared with published ones. Scripts `10`–`12` re-run the evaluation on the full public set with the benchmark's own judge prompt, the setup that Latent's post also uses:

- **Questions:** all 860 public examples.
- **Prompt:** the dataset's own `full_prompt` for each example, sent as a single user turn. The earlier protocol used one fixed system prompt for every question, while the dataset has 504 different instructions.
- **Generation** (`10_gen_facts_full.py`): greedy, thinking disabled, 1,024-token cap. No document is truncated. With `--lora` it answers with one or more LoRA adapters applied to the base model at run time, instead of a merged model.
- **Judge** (`11_judge_facts.py`): `claude-opus-5` at its API defaults, with the `json` judge prompt that ships with the benchmark (`evaluation_prompts.csv`). It labels every sentence as supported, unsupported, contradictory, or not needing attribution. An answer is grounded only if no sentence is unsupported or contradictory.
- **No eligibility filter**, and a single judge. The official leaderboard averages three judges and filters ineligible answers, so these are not leaderboard numbers either.
- **Report** (`12_facts_report.py`): grounded rate with a 95% interval, share of unsupported sentences, answer length, and a paired comparison against the base model.

The judge runs through the Message Batches API. Judging 860 answers cost $33–40 per model.

**Sanity check against a published baseline.** Our base model scores 40.0% and averages 222 words per answer. Latent's post reports 40% and 221 words for the same model with the same judge.

### Cheaper judges for training labels (`13`, and the v4 pilot)

Building pairs needs thousands of sentence-level judgments, so we checked whether a cheaper model can stand in for `claude-opus-5`. Each candidate judged answers that Opus had already judged, with the same prompt:

| Answers | Candidate judge | Agreement with Opus | Its "not grounded" confirmed by Opus | Its "grounded" confirmed by Opus |
|---|---|---|---|---|
| 150 FACTS answers | `claude-haiku-5-5` | 78% | 67 of 96 | 50 of 54 |
| 150 FACTS answers | `claude-sonnet-5-5` | 87% | 71 of 91 | 59 of 59 |
| 241 news and web attempts | `claude-haiku-5-5` | 72% | 78 of 140 | 95 of 101 |
| 241 news and web attempts | `claude-sonnet-5-5` | 76% | 82 of 137 | 102 of 104 |

- **Both cheaper judges are stricter than Opus.** On the news and web attempts they call 57–58% not grounded, against 35% for Opus.
- **Their "grounded" can be trusted; their "not grounded" cannot.** About 4 in 10 of the answers they reject on news and web are fine for Opus.
- **Cost per 1,000 judgments through the Batches API,** on FACTS answers: about $1 (Haiku), $13 (Sonnet) and $43 (Opus). News and web attempts are shorter and cost about half.

### v3: verified minimal edits on test-like prompts (`14`–`16`, piloted only)

**Idea.** Fix two weaknesses of v2: its training prompts did not look like FACTS, and its edits mostly deleted text.

- `14_build_v3_prompts.py` builds 5,996 prompts with specific questions over documents from 13 sources (contracts, technical support, manuals, medicine, finance, web pages, general knowledge), in 16 instruction formats. No FACTS document or question is used.
- `16_build_v3_pairs.py` labels the base answers with the benchmark's judge prompt, asks an editor (Claude Sonnet) to rewrite only the flagged sentences, judges the rewrite again, and keeps the pair only if the rewrite is fully grounded and close in length to the original.

**Pilot on 60 prompts.** 35% (Opus) to 43% (Sonnet) of the base answers had a flagged sentence, and 85–90% of the rewrites passed verification. The estimate for the full set was 1,400–1,700 pairs for $85 with Sonnet as the label judge, or $221 with Opus. The full run was not done, because v4 was run instead.

### v4: judge-ranked samples (`17`–`22`)

**Idea.** The model answers each training prompt several times, a judge rates each attempt for grounding, and DPO teaches the model to prefer its better attempts. The idea of training a model on its own ranked attempts comes from Latent's post. The pipeline below is our own.

1. **Prompts** (`18_build_v4_prompts.py`). 3,000 training prompts in RAGTruth style: 1,500 news summaries (CNN/DailyMail, "Summarize the following news within N words") and 1,500 web questions with three passages each (MS MARCO). Another 300 are held out as a dev set.
2. **Attempts** (`19_gen_samples.py`). For each training prompt, the greedy answer plus four samples at temperature 0.7. That gives 15,000 attempts, 12,244 of them distinct.
3. **Labels** (`20_build_v4_pairs.py`). `claude-opus-5` labels every distinct attempt sentence by sentence with the benchmark's judge prompt, the same standard as the evaluation. It finds 39% of the attempts not grounded.
4. **Pairs.** For each prompt, the rejected answer is the attempt with the most flagged sentences, and the chosen answer is a fully grounded attempt of similar length (0.75 to 1.33 times the words). Prompts where every attempt is grounded, or none is, give no pair.
   - **Result:** 1,293 pairs from the 3,000 prompts (1,073 news, 220 web).
   - Chosen and rejected answers have the same length on average (110 and 112 words).
   - In 838 pairs the rejected answer has a single flagged sentence.
5. **DPO** (`17_train_dpo.py`). The LoRA setup of v2 (r=32, β=0.05, learning rate 1e-5, cosine schedule), effective batch 8, 3 epochs (486 steps, 70 minutes). The share of training pairs where the model prefers the chosen answer rose from 28% to about 83%.
6. **Checkpoint choice on the dev set** (`21_gen_lora_checkpoints.py`, `22_judge_answers.py`). The 300 held-out news and web prompts, judged like the evaluation:

   | Model | Grounded | Unsupported sentences | Avg. words |
   |---|---|---|---|
   | Base | 66.3% | 10.2% | 78 |
   | v4 after 2 epochs (step 300) | 84.3% | 4.5% | 77 |
   | v4 after 3 epochs (step 486) | 87.7% | 3.3% | 73 |

   The final checkpoint fixes 75 answers and breaks 11 (+21.3 points, 95% CI +15.8 to +26.9). These dev answers come from the adapter applied to the base model at run time.
7. **FACTS evaluation.** The final checkpoint was evaluated on FACTS in two forms: merged into `qwen3_8b_dpo_v4_merged`, as `17` leaves it, and as the adapter applied at run time (`10_gen_facts_full.py --lora`). The two forms give different answers, for the reason in the [next section](#the-bf16-merge-loses-most-of-the-update-24).

**Design choices:**
- **A judge does the scoring,** and it is the evaluation's own judge model and prompt.
- **Pairs only where the attempts disagree.** A judge's labels are nearly binary, so only 43% of the prompts give a pair.
- **Length rule.** The chosen and rejected answers must be close in length.
- **Short training.** 486 optimizer steps.

**How this relates to Latent's work.** v4 takes its starting idea from their post and is not a reproduction of it. Their pipeline differs on each of these points: it rates the attempts with its own scorer and states that no judge model is used in training, it ranks the attempts of every prompt, it applies a length rule only in a control run, and its chart for this model shows about 1,500 steps. Its scorer and hyperparameters are not published.

**Cost.** Labeling the 12,244 attempts cost about $264 through the Batches API. A cheaper screening judge, with Opus checking only the two selected attempts, would have cost about $54 but kept 10 pairs instead of 23 on the 60-prompt pilot.

### The bf16 merge loses most of the update (`24`)

**What we saw.** The merged v4 model and the v4 adapter are the same checkpoint, yet they give the same answer on only 65 of the 860 FACTS questions, and on 43 of the 300 dev prompts.

**Why.** `04`, `07` and `17` load the base model in bf16 and end with `merge_and_unload()`. That adds the LoRA update to each weight and stores the sum in bf16.
- A bf16 number keeps 8 significant bits, so neighbouring values are 0.4% to 0.8% apart.
- The trained update is about 0.06% of the weights (ratio of norms).
- So in most entries the sum rounds back to the original weight.

Applied at run time, the adapter stays a separate low-rank path next to each weight, and its small numbers are never added to large ones.

**Measured on v4** (`24_merge_check.py`, over the 252 matrices the adapter touches):
- 84.0% of the entries of the merged model are identical to the base model's.
- The update that the merged model carries differs from the trained update by 84% of its norm. The cosine between the two is 0.57.

**Effect on FACTS.** The adapter applied at run time scores 60.9%, and the merged model 55.9%. On the same 860 questions, the adapter alone is grounded on 93 and the merged model alone on 50 (+5.0 points, 95% CI +2.3 to +7.7, p < 0.001).

**v1 and v2 were merged the same way, and their adapters were not kept.** A one-off check compared a sample of 9 million entries, from 21 matrices in layers 6, 18 and 30, with the base model:

| Merged model | Entries identical to base | Change against the base weights (ratio of norms) |
|---|---|---|
| v1 | 98.1% | 0.00002 |
| v2 | 87.6% | 0.00038 |
| v4 | 86.0% | 0.00045 |

- **v1's merged model is almost the base model.** Its null result cannot separate a weak method from a lost update.
- **v2's 49.0% is the score of a partly merged model.** The adapter itself was never evaluated.

`24_merge_check.py <base> <merged_dir>` runs this comparison over all the projection matrices.

**What to do.** Keep the adapter and apply it at run time, for evaluation and for serving. Merging in float32 would not help if the model is then loaded in bf16, because the weights are rounded the same way at load.

---

## Results

### Full public set (860 questions, judge `claude-opus-5`)

| Model | Grounded | 95% CI | Unsupported sentences | Avg. answer length |
|---|---|---|---|---|
| Qwen3-8B base | 40.0% (344/860) | 36.8–43.3 | 16.2% | 222 words |
| + DPO v2 (minimal-edit), merged | 49.0% (421/860) | 45.6–52.3 | 13.6% | 185 words |
| + DPO v4 (judge-ranked samples), merged | 55.9% (481/860) | 52.6–59.2 | 10.4% | 201 words |
| + DPO v4 (judge-ranked samples), adapter applied at run time | **60.9%** (524/860) | 57.6–64.1 | 8.9% | 197 words |

"Merged" is the LoRA adapter merged into bf16 weights, which [loses most of the update](#the-bf16-merge-loses-most-of-the-update-24). The two v4 rows are the same checkpoint.

For reference, Latent's post reports 40% → 76% for the same base model with its own pipeline, and answers of about the same length (221 → 216 words).

Paired against the base model (exact McNemar test):

| Model | Fixed | Broken | Difference | 95% CI | p-value |
|---|---|---|---|---|---|
| v2, merged | 140 | 63 | +9.0 points | +5.8 to +12.1 | < 0.001 |
| v4, merged | 176 | 39 | +15.9 points | +12.8 to +19.1 | < 0.001 |
| v4, adapter | 212 | 32 | **+20.9 points** | +17.7 to +24.2 | < 0.001 |

Between the two merged models, v4 beats v2 by 7.0 points: v4 alone is grounded on 131 questions and v2 alone on 71 (p < 0.001). The judge returned a verdict for all 860 answers of every model.

v1 was generated (`facts_full/preds_dpo_v1.jsonl`) but not judged. 26% of its answers are identical to the base model's.

The v4 adapter also answered FACTS at steps 150 and 300 (`facts_full/preds_dpo_v4_step150.jsonl`, `preds_dpo_v4_step300.jsonl`). Those answers are not judged.

**Does the gain come from shorter answers?** Against the base model, v2 writes 17% fewer words, merged v4 9% fewer, and v4 with the adapter 11% fewer. Splitting the questions by how the length of each model's answer compares with the base answer, each cell gives the number of questions and the grounded rate of the base model → the model on them:

| Model | Answer more than 20% shorter | Up to 20% shorter | Same length or longer |
|---|---|---|---|
| v2, merged | 341: 31.7% → 51.3% | 280: 38.6% → 44.6% | 239: 53.6% → 50.6% |
| v4, merged | 193: 32.6% → 56.0% | 335: 32.2% → 51.9% | 332: 52.1% → 59.9% |
| v4, adapter | 247: 27.1% → 55.9% | 306: 38.2% → 59.5% | 307: 52.1% → 66.4% |

- **v2 improves by removing content.** Where it writes as much as the base model, it is no more grounded.
- **v4 improves in every group, in both forms.** On the 307 questions where the adapter's answer is as long as the base answer or longer, it fixes 58 and breaks 14 (p < 0.001). For the merged model that is 45 fixed and 19 broken on 332 questions (p = 0.002).

This split is not a clean control: a model that drops unsupported claims gets shorter and better grounded at once.

### General ability: MMLU and GSM8K (`23`)

Fine-tuning for one behavior can damage others. We checked two benchmarks that need no judge, with the setup of the grounding evaluation (single user turn, thinking disabled, greedy):

- **MMLU:** all 14,042 test questions, zero-shot. The output is constrained to one of the four letters, because without that the model reasons instead of answering.
- **GSM8K:** the 1,319 test problems, free generation, graded on the final number.

| Benchmark | Model | Correct | vs. base: fixed / broken | Difference (95% CI) | p-value |
|---|---|---|---|---|---|
| MMLU | Qwen3-8B base | 69.9% (9,811/14,042) | | | |
| MMLU | v4, merged | 69.8% (9,802/14,042) | 90 / 99 | −0.1 points (−0.3 to +0.1) | 0.56 |
| MMLU | v4, adapter | 69.9% (9,821/14,042) | 124 / 114 | +0.1 points (−0.1 to +0.3) | 0.56 |
| GSM8K | Qwen3-8B base | 93.8% (1,237/1,319) | | | |
| GSM8K | v4, merged | 93.7% (1,236/1,319) | 15 / 16 | −0.1 points (−0.9 to +0.8) | 1.00 |
| GSM8K | v4, adapter | 93.9% (1,238/1,319) | 20 / 19 | +0.1 points (−0.9 to +1.0) | 1.00 |

**v4 changes neither score.** The intervals exclude a loss larger than 0.3 points on MMLU and 0.9 points on GSM8K. The absolute numbers are zero-shot with a forced letter, so they are not comparable with published scores.

### Earlier protocol (first 100 examples, judge `claude-opus-5-5`)

These numbers use our own judge prompt and a fixed system prompt. They overstate the gain: on the same 100 questions, the full-set protocol gives 44% → 51% for v2.

| Model | Grounding | Eligibility | **Final (eligible ∧ grounded)** | Avg. answer length |
|---|---|---|---|---|
| Qwen3-8B base | 52% | 88% | **49%** | 195 words |
| + DPO v1 (probe-guided) | 52% | not run | not run | 188 words |
| + DPO v2 (minimal-edit) | **68%** | 83% | **59%** | 151 words |

Paired comparison against the base model on the same 100 questions (exact McNemar test):

| Comparison | Base ✗ → model ✓ (fixed) | Base ✓ → model ✗ (broken) | p-value |
|---|---|---|---|
| v1, grounding | 7 | 7 | 1.00 |
| v2, grounding | 22 | 6 | **0.004** |
| v2, final score | 20 | 10 | 0.10 |

For v2 grounding, 46 questions are right for both models and 26 are wrong for both.

### Takeaways

- **v1 barely changed the model, so its result says little about probe-guided pairs.** On the full set, 26% of its answers are word-for-word identical to the base model's and the average length is the same. It trained for only ~84 optimizer steps at a learning rate of 5e-6, and the merge then left 98% of the sampled weights identical to the base model's. The probe is also weak: a test AUROC of 0.74 with a train AUROC of 1.00 is an overfit reward signal.
- **v2 gives a significant gain in grounding** (+9 points on the full set), from only 530 pairs and ~66 optimizer steps.
- **Most of that gain comes from saying less.** Where v2 writes as much as the base model, it is no more grounded.
- **v4 is the best result: +20.9 points with the adapter applied at run time, and it holds where the answers are not shorter.** It trained only on news summaries and web questions, and it still improves on the medical, legal, financial and technical documents of FACTS. MMLU and GSM8K scores do not move.
- **Evaluate the adapter, not a bf16 merge.** The merge cost v4 5 points on FACTS, and it left 84% of the adapted weights identical to the base model's.
- **There is room to improve.** Latent's post reports 76% for this base model with the same evaluation setup, against our 60.9%. The two pipelines differ, so read that as context and not as a like-for-like comparison. What we would try next:
  - **More pairs.** Only 1,293 of the 3,000 prompts gave one. A scorer that ranks every attempt, as theirs does, would use all of them.
  - **Longer training.** We stopped at 486 steps with the loss still falling.
  - **A second round:** regenerate with the trained model, relabel, and train again. Their post reports a further gain from this.

### Caveats

- **One run, one judge.** The full-set numbers come from a single training run per variant, a single generation pass, and a single judge.
- **The v4 adapter was scored on FACTS after the merged model.** The same checkpoint was scored in both forms, and the higher number is the headline. The reason to prefer it does not depend on FACTS: the weight comparison shows that the merged model is a rounded copy of the trained one.
- **v1 and v2 were only evaluated as bf16 merges,** and their adapters were not kept. Their numbers are for models that carry part of their training.
- **General ability was checked on two benchmarks only,** MMLU and GSM8K, both zero-shot.
- **v4's training labels come from the judge model and prompt that grade the evaluation.** No FACTS question or document is used in training, but the model may partly learn that judge's particular idea of "supported". Grading the FACTS answers with a second judge would show how much.
- **Judge and editor are both Claude in v2.** Claude Sonnet wrote the v2 training targets with a prompt close to a grounding judge's. Some of the gain may be the model learning to satisfy Claude's own idea of "grounded".
- **Not comparable to the public leaderboard.** The official FACTS Grounding benchmark averages three judge models and filters ineligible answers.
- **Eligibility was not measured under the full-set protocol.** Under the earlier protocol it dropped from 88% to 83% for v2.
- **The earlier-protocol numbers are noisy:** 100 questions give roughly ±10 points.
- **No hyperparameter search and a single seed.** v4 used a dev set only to choose between two checkpoints.

---

## Reproducing

We ran everything on one **NVIDIA A100 PCIe 40 GB** (Vast.ai PyTorch image), with Python 3.12.

```bash
cd grounding_dpo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=...              # needed by every script that calls a judge or editor
export OPUS_MODEL_ID=claude-opus-5-5       # judge of the earlier protocol, 05*–09 (default)
export EDITOR_MODEL_ID=claude-sonnet-5-5   # v2 and v3 editor (default)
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

# Full-set evaluation (outputs in facts_full/)
python 10_gen_facts_full.py base Qwen/Qwen3-8B
python 10_gen_facts_full.py dpo_v1 ./qwen3-8b-dpo-merged
python 10_gen_facts_full.py dpo_v2 ./qwen3_8b_dpo_v2_merged
python 11_judge_facts.py base --pilot 12   # optional: 12 calls to check the output and the cost
python 11_judge_facts.py base
python 11_judge_facts.py dpo_v2
python 12_facts_report.py base dpo_v2

# v4: judge-ranked samples (outputs in v4/)
python 18_build_v4_prompts.py                                      # → v4/prompts.jsonl
python 19_gen_samples.py Qwen/Qwen3-8B v4/prompts.jsonl v4/attempts_base.jsonl 4
python 20_build_v4_pairs.py --pilot 60                             # optional: check yield and cost first
python 20_build_v4_pairs.py                                        # → v4/pairs.jsonl (about $264 of judge calls)
python 17_train_dpo.py v4 v4/pairs.jsonl                           # → v4/adapter/, qwen3_8b_dpo_v4_merged/
python 21_gen_lora_checkpoints.py v4/prompts.jsonl dev v4/dev v4/adapter/checkpoint-300 v4/adapter/checkpoint-486
python 22_judge_answers.py v4/prompts.jsonl v4/dev/answers_base.jsonl v4/dev/answers_checkpoint-300.jsonl v4/dev/answers_checkpoint-486.jsonl
python 10_gen_facts_full.py dpo_v4 ./qwen3_8b_dpo_v4_merged
python 11_judge_facts.py dpo_v4
# The same checkpoint as an adapter applied at run time. Steps 150 and 300 were generated too, and not judged.
python 10_gen_facts_full.py --lora Qwen/Qwen3-8B dpo_v4_step150=v4/adapter/checkpoint-150 \
    dpo_v4_step300=v4/adapter/checkpoint-300 dpo_v4_step486_lora=v4/adapter/checkpoint-486
python 11_judge_facts.py dpo_v4_step486_lora
python 12_facts_report.py base dpo_v2 dpo_v4 dpo_v4_step486_lora

# What the merge lost, and general ability (no judge calls)
python 24_merge_check.py Qwen/Qwen3-8B qwen3_8b_dpo_v4_merged v4/adapter/final
python 23_capability_check.py gen base Qwen/Qwen3-8B
python 23_capability_check.py gen dpo_v4 qwen3_8b_dpo_v4_merged
python 23_capability_check.py gen dpo_v4_adapter Qwen/Qwen3-8B v4/adapter/checkpoint-486
python 23_capability_check.py report base dpo_v4 dpo_v4_adapter

# Judge comparison and the v3 pilot
python 13_judge_agreement.py claude-sonnet-5-5 75
python 14_build_v3_prompts.py                                      # → v3/prompts.jsonl
python 15_gen_answers.py Qwen/Qwen3-8B v3/prompts.jsonl v3/answers_base.jsonl
python 16_build_v3_pairs.py --pilot 60
```

`v4/dev/answers_base.jsonl` is the greedy attempt of each dev prompt, taken from `v4/attempts_base.jsonl`. `v4/adapter/checkpoint-486` and `v4/adapter/final` hold the same adapter.

The dev answers of the other checkpoints (every 50 steps) were generated with `21` in the same way, and not judged. `v4/dev/answers_merged.jsonl` was generated with `15_gen_answers.py` from the merged model, on the dev rows of `v4/prompts.jsonl`.

`11`, `12` and `22` use `claude-opus-5` as the judge; set `JUDGE_MODEL_ID` to change it. Every script that calls the judge goes through the Message Batches API unless it is run with `--pilot`.

**Cached outputs.**
- `05d`, `06`, `08` and `09` resume: they skip indices already present in their results files.
- The generation steps skip work when their prediction file already exists.
- This folder ships those files, so the eval scripts will just re-print the results above. Delete the corresponding outputs to recompute.

**Memory.** vLLM is configured with `gpu_memory_utilization=0.92`, so only one model fits in memory at a time. The scripts free the GPU between the base and DPO generation runs.

---

## Contents

| Path | What it is |
|---|---|
| `01_…py` – `24_…py`, `facts_judge.py` | Pipeline scripts, exactly as run, and the shared judge helpers used from `13` on. Some comments and log messages in the early scripts are in Spanish. |
| `facts_full/` | Full-set evaluation on all 860 questions: answers of base, v1, v2 and v4 (`preds_*.jsonl`), per-sentence judge labels and verdicts (`judge_*.jsonl`), the summary, the raw judge outputs (`raw/*.jsonl.gz`), and the judge comparison (`agreement_*.jsonl`). For v4, `dpo_v4` is the merged model and `dpo_v4_step150`, `dpo_v4_step300` and `dpo_v4_step486_lora` are the adapter applied at run time. Only the last of the three is judged. |
| `capability/` | MMLU and GSM8K answers, with the parsed answer and whether it is correct, for the base model, the merged v4 model (`dpo_v4`) and the v4 adapter (`dpo_v4_adapter`). |
| `v4/` | The v4 run: the five attempts per prompt (`attempts_base.jsonl`), the Opus labels for every attempt (`screen__claude-opus-5.jsonl`), the 1,293 training pairs (`pairs.jsonl`), the training log (`adapter/train_log.json`), and the dev set (`dev/`). The dev set has the answers of the adapter every 50 steps and of the merged model, and the verdicts for the base model and steps 300 and 486. The Haiku and Sonnet labels of the 60-prompt pilot are there too. |
| `v3/` | Outputs of the 60-prompt v3 pilot with each label judge: labels, rewrites, and the pilot pairs. |
| `probe.joblib` | The trained layer-24 probe (`{"probe": sklearn pipeline, "layer": 24}`). |
| `eval_base.json`, `eval_dpo.json` | FACTS predictions from the first protocol (300 questions): base and v1. |
| `eval_base_v2.json`, `eval_dpo_v2.json`, `eval_dpo_v2_minimal.json` | FACTS predictions from the final protocol (100 questions): base, v1 and v2. |
| `judge_results_v2.jsonl` | Opus grounding verdicts for base and v1. |
| `judge_results_dpo_v2_minimal.jsonl` | Opus grounding verdicts for v2. |
| `eligibility_results_v2.jsonl` | Opus eligibility verdicts for base and v2. |
| `dpo_v2_checked_ids.txt` | GovReport indices that `06` processed (its resume log). |

**Left out because of size** (see `.gitignore`):
- The probe features (`X_*.npy`, `y_*.npy`, ~82 MB).
- The v1 rollouts and pairs (`rollouts.jsonl` 23 MB, `dpo_pairs.jsonl` 7.7 MB).
- The v2 rollouts and pairs (`dpo_v2_rollouts.json` 53 MB, `dpo_v2_minimal_pairs.jsonl` 20 MB).
- The v3 and v4 prompt files (`v3/prompts.jsonl` 86 MB, `v4/prompts.jsonl` 16 MB), which `14` and `18` rebuild, and the v3 base answers.
- The LoRA checkpoints and the merged models (16 GB each).

## Trained models

The trained models are not stored in git:
- `v4/adapter/final`: the v4 LoRA adapter (350 MB). Applied to Qwen3-8B at run time, it is the model that scores 60.9%.
- `qwen3_8b_dpo_v4_merged`: the same adapter merged into bf16 weights (55.9%).
- `qwen3-8b-dpo-merged`: v1, probe-guided, merged.
- `qwen3_8b_dpo_v2_merged`: v2, minimal-edit, merged.

The adapter loads on top of Qwen3-8B with PEFT, or with vLLM's `enable_lora`. Each merged checkpoint loads directly with `transformers` or vLLM, using the Qwen3-8B tokenizer and chat template. Download links will be added here once they are uploaded.
