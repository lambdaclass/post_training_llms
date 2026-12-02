# Grounding DPO on Inkling 2 Mini

The [`grounding_dpo/`](../grounding_dpo/) pipeline for Qwen3-8B, ported to **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, released 2026-11-20): a 26.4B-parameter mixture-of-experts model in which 12 of the 24 decoder layers run three times with shared weights.

**Status (2026-12-02): first full run finished on one A100 80 GB.** DPO v2 scores 80.9% on FACTS Grounding against 79.4% for the base model, a difference that cannot be told apart from zero (p = 0.28). DPO v1 is trained and has its FACTS answers, but they are not judged yet. See [Results](#results).

The method is unchanged: build preference pairs from the model's own answers, either ranked by a hidden-state probe (v1) or minimally edited by Claude (v2), train with DPO, and evaluate on FACTS Grounding. What changes is almost everything around the model.

---

## Results

One run, one seed, one judge. Read the [caveats](#caveats) before quoting any of it.

**FACTS Grounding** (860 public examples, the benchmark's own judge prompt, `claude-opus-5` as the only judge, no eligibility filter). Every model answers without thinking (see below).

| Model | Grounded | 95% CI | Unsupported sentences | Avg. words | Hit the 1,024-token cap |
|---|---|---|---|---|---|
| Inkling 2 Mini base | 683/860 (79.4%) | 76.6–82.0 | 3.5% | 196 | 5 |
| + DPO v2 (minimal-edit) | 696/860 (80.9%) | 78.2–83.4 | 3.0% | 194 | 7 |
| + DPO v1 (probe-guided) | not judged | | | 197 | 9 |

The judge returned a verdict for all 860 answers of both judged models. Under the same protocol, `grounding_dpo/` reports 40% for Qwen3-8B base, so there is far less room to improve here.

**DPO v2 did not measurably improve grounding.** Paired against base it fixes 68 answers and breaks 55: +1.5 points, 95% CI −1.0 to +4.0, McNemar p = 0.28.

- **The adapter did learn its training pairs.** The share of pairs where the model prefers the edited answer rose from about 50% to about 80% in the second epoch, and the loss fell from 0.693 to 0.636 (`adapters/dpo_v2/training_log.json`). That preference did not carry over to FACTS.
- **Answer length did not change.** On Qwen3-8B the same recipe gave +9.0 points (40.0% → 49.0%), mostly by making answers shorter (222 → 185 words). Here answers stay at 196 → 194 words.
- **Almost every answer changes anyway.** Decoding is greedy, yet only 83 of the 860 v2 answers are identical to the base model's. Of the 123 verdicts that differ, 122 are on answers that changed. On the 83 identical answers the judge changed its verdict once.

**DPO v1 is trained but not judged.** The judge batch was refused because the API workspace had reached its usage limit. The answers are in `facts_full/preds_dpo_v1.jsonl`; `08_judge_facts.py dpo_v1` followed by `09_facts_report.py base dpo_v2 dpo_v1` completes the table, for about $34. The training gives no reason to expect a gain: over its single epoch (609 pairs, 39 optimizer steps) the model preferred the chosen answer in 39% to 53% of pairs, which is chance, and the loss ended above where it started (0.708 against 0.693). Its answers still differ from the base model's in 764 of 860 cases. A judged v1 would therefore also show how many verdicts move when the weights change without a learned preference, which is the comparison the v2 result is missing.

**Probe** (`01`, RAGTruth, 4,000 training and 1,000 test responses). AUROC of a linear probe on the mean response hidden state, averaged over the 12 looped layers in each pass:

| Loop pass | Validation AUROC | Test AUROC |
|---|---|---|
| 1 | 0.69 | 0.67 |
| 2 | 0.78 | 0.73 |
| 3 | 0.79 | 0.73 |

The hallucination signal is clearly stronger after the first pass and about the same in passes 2 and 3. The visit selected on validation is layer 14 in pass 2 (0.83); refit on all training rows it scores 0.727 on test (0.998 on train, so it overfits, like the Qwen3-8B probe at 0.736). Per-visit test values are noisy: neighbouring visits differ by up to 0.17. The six layers after the loop score about 0.72 on validation and 0.55 on test, a gap we have not explained. All 48 values are in `probe_auroc_by_visit.json`.

**Pairs.** v2: Claude checked 794 base answers and flagged 557 (70%), returning a minimal edit for each. Of the 800 answers, 3 hit the token cap and were skipped, and 3 calls keep coming back as truncated JSON. v1: 609 pairs from 3,000 prompts, mean risk gap 0.34.

---

## What changes with respect to Qwen3-8B

Each row was checked on the GPU box with the versions pinned in `requirements-*.txt`.

| | Qwen3-8B (`grounding_dpo/`) | Inkling 2 Mini (here) |
|---|---|---|
| **Environments** | One (`requirements.txt`). | Two, and they cannot be merged. Unsloth 2026.11.13 supports Inkling 2 but still declares `transformers<=5.17`, while the model needs `>=5.24`. vLLM 0.34.0 only knows Inkling v1; Inkling 2 needs a build of vLLM `main`, which pins a different torch. `setup_env.sh` builds both. |
| **Loading for probing and training** | `AutoModelForCausalLM` in bf16. | Unsloth `FastModel` in 4-bit: 14.5 GiB on the GPU, loaded in 14 s. The class is `Inkling2LoopForConditionalGeneration` and it comes with a processor, not a bare tokenizer. |
| **Turning thinking off** | `enable_thinking=False`. | There is no off switch. `enable_thinking=False` is ignored without a warning and leaves the effort at 0.9. `reasoning_effort="none"` still produces a thinking message. We set the lowest effort and prefill `<|message_model|><|content_text|>`, which makes the model answer directly (`common.render_prompt`). |
| **Probe features** | Hidden state of layer 24. | `output_hidden_states=True` returns 49 tensors: the embeddings and one per layer *visit* (6 + 3×12 + 6 = 48). `01` fits one probe per visit and picks the visit on a validation split. |
| **LoRA targets** | All linear layers (v1), attention + MLP projections (v2). | Attention projections only. vLLM runs the routed experts in their released NVFP4 / MXFP8 form and rejects bf16 expert weights, so a merged expert LoRA cannot be served. |
| **Merging** | `merge_and_unload()` and save. | `06_merge_lora.py`: adds the LoRA deltas to the bf16 attention matrices of the released checkpoint and copies everything else untouched. |
| **Starting a training run** | Nothing special. | A warm-up pass first. If the first batch a process sees is long, that step runs out of memory on an 80 GB card; the same batch takes 53 GiB after shorter ones. `05` therefore runs 12 pairs, shortest first, at learning rate 0 before training. |
| **Generation engine** | vLLM 0.34.0. | vLLM `main` at commit `d98eaeac8`. Generating with transformers is not an option for the rollouts: about 2 to 4 tokens per second. |

### Thinking, in more detail

The chat template writes the effort as a system line (`Thinking effort level: 0`) and the model then opens a `<|content_thinking|>` message before its answer, at every effort level. On 48 FACTS prompts at `reasoning_effort="none"` the answers averaged 847 tokens against 266 with the prefill, and 4 of the 48 ran into the 2,048-token cap.

The prefill also keeps training and inference aligned. TRL renders a DPO pair as `...<|message_model|>` + `<|content_text|>answer<|end_message|>`, so the tokens the model is trained on are the tokens it generates after the prefill. Stripping the thinking block from sampled answers would not give that: the model would be trained on answers that follow the prompt directly and then asked to produce answers that follow its own reasoning.

`00_check_env.py` asserts all of this, because every one of these failures is silent.

### The loop and the probe

Layers 0-5 run once, layers 6-17 run three times, layers 18-23 run once. Passes 2 and 3 do not continue from the previous pass: each one restarts from the output of layer 5 and receives "messages" computed from the previous pass. The three passes over the same layer give clearly different vectors (cosine similarity between 0.26 and 0.94 in a spot check), so "which layer" becomes "which layer in which pass". `visits.json` and `probe_auroc_by_visit.json` label each visit as `L13/pass2`.

### Why LoRA only on attention

Unsloth can put LoRA on the 128 routed experts of each layer, and that trains fine (810M trainable parameters at r=32). The problem comes afterwards. Unsloth's `save_pretrained_merged(..., "merged_16bit")` dequantizes the experts to bf16 (50 GB on disk), and vLLM refuses that checkpoint:

```
ValueError: model.layers.0.mlp.experts.w13_weight: BF16 expert weights are not supported;
the Inkling2 experts are NVFP4 / MXFP8, as declared per tensor in the checkpoint's hf_quant_config.json
```

Transformers can run a model with tuned experts, at 2 to 4 tokens per second. vLLM's source also has a runtime LoRA path for Inkling 2 that covers attention only; it expects adapters in the checkpoint's own tensor names and was not tried here.

So `05` trains the attention projections (`q`, `k`, `v`, `o` and the output gate), and `06` writes a checkpoint with the size and layout of the original, which vLLM serves exactly like the base model. Base and tuned model then go through the same engine and the same expert kernels, which is what a before/after comparison needs.

`06` was checked against Unsloth's own merge on an adapter with random weights: all 1,068 non-expert tensors came out bit-identical in the two exports, the expert tensors in ours are bit-identical to the released checkpoint, and vLLM loaded ours (18.2 GiB) and generated coherent answers that differ from the base model's.

---

## Running it

```bash
cd inkling2mini
./setup_env.sh                       # two environments under /workspace/venvs
TRAIN=/workspace/venvs/train/bin/python
VLLM=/workspace/venvs/vllm/bin/python

export ANTHROPIC_API_KEY=...         # needed by 04 and 08
export EDITOR_MODEL_ID=claude-sonnet-5-5   # v2 editor (default)
export JUDGE_MODEL_ID=claude-opus-5        # FACTS judge (default)
```

The scripts read and write files in the current directory, so run them from this folder.

```bash
$TRAIN 00_check_env.py               # asserts the facts in the table above

# v1: probe-guided pairs
$TRAIN 01_train_probe.py             # → probe.joblib, probe_auroc_by_visit.json, X_*/y_*.npy
$VLLM  02_generate.py                # → rollouts.jsonl
$TRAIN 03_score_pairs.py             # → dpo_pairs.jsonl
$TRAIN 05_train_dpo.py v1            # → adapters/dpo_v1
$TRAIN 06_merge_lora.py adapters/dpo_v1 models/inkling2mini_dpo_v1

# v2: minimal-edit pairs
$VLLM  04_gen_minimal_pairs.py       # → dpo_v2_rollouts.json, dpo_v2_minimal_pairs.jsonl (--rollouts-only: GPU part only)
$TRAIN 05_train_dpo.py v2            # → adapters/dpo_v2
$TRAIN 06_merge_lora.py adapters/dpo_v2 models/inkling2mini_dpo_v2

# FACTS Grounding, all 860 public examples
$VLLM  07_gen_facts.py base unsloth/Inkling-2-Mini
$VLLM  07_gen_facts.py dpo_v2 models/inkling2mini_dpo_v2
$VLLM  08_judge_facts.py base --pilot 12   # sanity check and cost estimate
$VLLM  08_judge_facts.py base
$VLLM  08_judge_facts.py dpo_v2
$VLLM  09_facts_report.py base dpo_v2
```

`01`, `02`, `03`, `04` and `07` take `--limit N` for a quick run on a few rows, and `05` takes `--max-steps N`. Only one model fits on the GPU at a time, so run the GPU scripts one after another.

`./run_all.sh` runs all of the above unattended: GPU steps one at a time, the Claude steps (v2 editor, FACTS judge) in the background, v2 before v1. It reads the API key from `/workspace/.env`, writes progress to `logs/status.log` and skips steps whose output already exists.

Hyperparameters are the ones of the Qwen3-8B runs (v1: r=16, α=32, β=0.1, lr 5e-6, 1 epoch, max length 2,560; v2: r=32, α=64, β=0.05, lr 1e-5, 2 epochs, max length 8,192; effective batch 16). Five things differ on purpose:

- **v1 rollouts** are one greedy answer plus four samples at T=0.7, as in Latent's write-up. The Qwen run used five samples at T=0.7.
- **v2 answers are capped at 1,536 tokens** instead of 768. Inkling 2 Mini writes longer answers to the GovReport requests: at 768 tokens, 7 of 8 were cut mid-sentence; at 1,536, none of 48 were (median 600 words). A 6,500-token document plus a 1,536-token answer still fits the DPO max length of 8,192.
- **LoRA dropout is 0** instead of 0.05, which is what Unsloth's optimized path supports.
- **FACTS generation uses a 40,960-token context** instead of 32,768. One prompt is 32,622 tokens with this tokenizer and would not leave room for its answer.
- **Truncated answers are dropped** before pairing (`03`, `04`), so an answer cut by the token cap never becomes a training target.

---

## Measurements

One NVIDIA A100 PCIe 80 GB. Peak memory is `torch.cuda.max_memory_allocated`.

| Step | Setting | Measured |
|---|---|---|
| Load for training | Unsloth, 4-bit | 14.5 GiB, 14 s |
| Generation, transformers | greedy, one prompt | 1.7 to 3.8 tok/s |
| Load in vLLM | released checkpoint | 18.2 GiB; engine ready in about 2 min (4 min the first time) |
| Generation, vLLM | 48 FACTS prompts (226 to 13,725 tokens), greedy, prefill | 410 and 504 tok/s (two runs) |
| Generation, vLLM | 16 prompts × 4 samples, T=0.7 | 777 and 1,078 tok/s (two runs) |
| Probe features (`01`) | RAGTruth, 48 visits per row | 1 to 2 rows/s |
| Probe scoring (`03`) | 240 answers | 0.64 s per answer |
| DPO v1 preset (`05`) | attention LoRA r=16, max length 2,560 | 7.5 s per pair, peak 75.6 GiB |
| DPO v1 preset, 40 GiB limit | same, with 40 GiB of the card held by another process | 5.5 s per pair, peak 31.7 GiB |
| DPO v2 preset (`05`) | attention LoRA r=32, real pairs (sequences of up to 8,042 tokens) | 22 s per pair; 46 to 55 GiB per micro-batch, by length |
| DPO v2 preset, 40 GiB limit | same, with 40 GiB of the card held by another process | out of memory (the long pairs need over 50 GiB each) |
| DPO v1, full run | 609 pairs, 1 epoch, 39 optimizer steps | 28.0 min (2.8 s per pair), peak 74.0 GiB |
| DPO v2, full run | 557 pairs, 2 epochs, 70 optimizer steps | 5 h 25 min (17.5 s per pair), peak 77.1 GiB |
| DPO with expert LoRA | attention + experts r=32, 6,500-token documents | 27 s per pair, peak 65.5 GiB |
| Merge (`06`) | 120 attention tensors | 16 s on CPU, 19 GB on disk |

**The peaks on the whole card are not minimum requirements.** After the first optimizer step Unsloth caches dequantized weights in whatever memory is free, which is why even the short-sequence preset peaks above 74 GiB. The "40 GiB limit" rows are the test of what fits a 40 GB card: v1 does, v2 as configured does not. Generation and probing fit either card.

**The first-batch memory spike.** The first full v2 run died on its first batch with 77 GiB allocated, although no pair needs more than 55 GiB. What we established: it happens when the first batch of the process is long, with any shuffle seed, with gradient accumulation of 1 or 16, and with Unsloth's prefix sharing, on-device checkpoint keeping and dequantization cache each turned off. It does not happen when shorter batches go first. We did not find the cause. The warm-up in `05` is a workaround, tested on the configuration that failed.

**Wall-clock of the full run**, GPU steps one at a time, model loading included:

| Step | Time |
|---|---|
| v2 rollouts (`04`, 800 answers) | 16 min |
| FACTS answers (`07`, 860 prompts) | 7 min per model |
| Probe (`01`, 5,000 RAGTruth rows) | 49 min |
| v1 rollouts (`02`, 15,000 answers) | 33 min |
| Probe scoring (`03`, 15,000 answers) | 2 h 16 min |
| DPO v2 (`05`) | 5 h 30 min |
| DPO v1 (`05`) | 30 min |
| Merge (`06`) | under 1 min per model |

That is about 10 GPU hours, over half of them the v2 training. The Claude steps ran alongside: about half an hour for the v2 edits with 4 workers, and 5 to 6 minutes per judge batch at $33 to $34 per model. For comparison, Latent's write-up reports 25 minutes for a Qwen3-8B training run on one A100.

---

## Caveats

- **The v2 difference is inside the noise.** With 860 questions, +1.5 points cannot be told apart from zero. There is one training seed and one judge pass per model, and no control that separates the effect of the learned preference from the effect of merely changing the weights (a judged v1 would be one).
- **v1 is not judged.** Its row in the results table is empty until `08` is run for it.
- **Thinking is off everywhere.** All scores are for answers forced to skip thinking; the same models with thinking on were not measured.
- **No hyperparameter search.** The presets are the Qwen3-8B ones, applied to attention only. Higher learning rates, more epochs, more pairs and expert LoRA were not tried, so this run does not show that DPO cannot move grounding on this model.
- **The probe-guided variant did not move grounding on Qwen3-8B** (see [`../grounding_dpo/README.md`](../grounding_dpo/README.md)). It is ported because the per-visit AUROC is cheap to get and interesting on a looped model, not because v1 is expected to work here.
- **QLoRA mismatch.** Training sees NF4-quantized attention and experts (Unsloth's 4-bit build). The merged model has the original bf16 attention plus the LoRA delta, and the released NVFP4 / MXFP8 experts. This is the usual QLoRA arrangement, but it has not been measured on this model.
- **Pinned to a vLLM commit, not a release.** `requirements-vllm.txt` should move to the first vLLM release that includes Inkling 2.
- **The speculative-decoding draft model** (`mtp.safetensors`) is copied into merged checkpoints unchanged. It was trained against the base model; it only matters if you turn speculative decoding on.

---

## Contents

| Path | What it is |
|---|---|
| `common.py` | Model ids, prompt rendering with the answer prefill, answer cleaning, visit labels, the Unsloth loader, response activations. |
| `00_check_env.py` | Asserts the model facts the pipeline depends on. |
| `01_train_probe.py` | One hallucination probe per layer visit on RAGTruth; keeps the best on validation. |
| `02_generate.py` | v1 rollouts with vLLM: 3,000 prompts × 5 answers. |
| `03_score_pairs.py` | Scores the rollouts with the probe and builds the v1 pairs. |
| `04_gen_minimal_pairs.py` | v2 pairs: base answers on GovReport, minimally edited by Claude. |
| `05_train_dpo.py` | DPO with Unsloth QLoRA and TRL, presets `v1` and `v2`. Saves the adapter. |
| `06_merge_lora.py` | Merges an attention-only adapter into the released checkpoint for vLLM. |
| `07_gen_facts.py` | Answers for the 860 public FACTS Grounding examples. |
| `08_judge_facts.py`, `09_facts_report.py` | FACTS judge and report. Copies of `grounding_dpo/11` and `12`, which do not depend on the model. |
| `run_all.sh` | The whole pipeline, unattended. |
| `setup_env.sh`, `requirements-*.txt`, `overrides-train.txt` | The two environments. |
| `probe.joblib`, `probe_auroc_by_visit.json`, `visits.json` | The selected probe (`{"probe", "visit", "label", "test_auroc"}`), the AUROC of all 48 visits, and the visit labels. |
| `facts_full/preds_<model>.jsonl` | FACTS answers of `base`, `dpo_v2` and `dpo_v1`. |
| `facts_full/judge_<model>__claude-opus-5.jsonl` | The judge's sentence labels and verdict for each answer of `base` and `dpo_v2`. |
| `facts_full/summary__claude-opus-5.json` | The numbers of the results table, as written by `09`. |
| `adapters/dpo_v1/training_log.json`, `adapters/dpo_v2/training_log.json` | Loss and DPO metrics logged during each training run. |
| `dpo_v2_checked_ids.txt` | GovReport indices that `04` has processed (its resume log). |

Left out because of size (see `.gitignore`): probe features, rollouts, pair files, adapter weights and merged models.
