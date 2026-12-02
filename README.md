# post_training_llms

Post-training experiments on open LLMs. Each experiment lives in its own folder with its scripts, results and README.

| Experiment | What it does | Headline result |
|---|---|---|
| [`grounding_dpo/`](grounding_dpo/) | DPO to reduce grounding hallucinations in Qwen3-8B. It compares three ways of building preference pairs (ranked by a hidden-state probe, minimally edited by Claude, and the model's own samples ranked by a judge), evaluated on FACTS Grounding. | Grounding 40% → 61% with DPO on judge-ranked samples of the model's own answers, with the LoRA adapter applied at run time (860 questions, benchmark's judge prompt, Claude Opus 5 judge) |
