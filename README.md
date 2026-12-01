# post_training_llms

Post-training experiments on open LLMs. Each experiment lives in its own folder with its scripts, results and README.

| Experiment | What it does | Headline result |
|---|---|---|
| [`grounding_dpo/`](grounding_dpo/) | DPO to reduce grounding hallucinations in Qwen3-8B. It compares probe-guided pairs against minimal-edit pairs written by Claude, evaluated on FACTS Grounding. | Grounding 52% → 68% with minimal-edit DPO (100 questions, Claude Opus judge) |
