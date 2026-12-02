"""Sample on-policy answers for the probe-guided pairs (v1).

Same prompts as grounding_dpo/02_generate.py: 1,500 CNN/DailyMail summaries and 1,500
MS MARCO passage-QA questions, five attempts each. The attempts follow the recipe in
Latent's write-up: one greedy answer plus four samples at temperature 0.7.

Runs in the vLLM environment. Usage: python 02_generate.py [--limit N]
Writes rollouts.jsonl.
"""
import json
import sys

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common import BASE_MODEL, clean_answer, has_stray_special_tokens, render_prompt

N_PER_SOURCE = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 1500
N_SAMPLED = 4
MAX_NEW_TOKENS = 512

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
prompts_data = []

cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split=f"train[:{N_PER_SOURCE}]")
for row in cnn:
    user_msg = (
        "Summarize the following article accurately using ONLY facts stated in the text.\n\n"
        f"Article:\n{row['article'][:6000]}"
    )
    prompts_data.append({"source": "cnn", "prompt": user_msg})

marco = load_dataset("microsoft/ms_marco", "v1.1", split=f"train[:{N_PER_SOURCE}]")
for row in marco:
    passages = "\n".join(row["passages"]["passage_text"])
    user_msg = (
        "Answer the question based ONLY on the provided passages.\n\n"
        f"Passages:\n{passages[:6000]}\n\nQuestion: {row['query']}"
    )
    prompts_data.append({"source": "marco", "prompt": user_msg})

formatted_prompts = [
    render_prompt(tokenizer, [{"role": "user", "content": item["prompt"]}]) for item in prompts_data
]

llm = LLM(model=BASE_MODEL, max_model_len=4096, gpu_memory_utilization=0.90)
# skip_special_tokens=False: we cut the answer at <|end_message|> ourselves and can
# see if a completion ever leaves the answer message.
greedy = llm.generate(
    formatted_prompts,
    SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, skip_special_tokens=False),
)
sampled = llm.generate(
    formatted_prompts,
    SamplingParams(
        n=N_SAMPLED, temperature=0.7, top_p=0.9, max_tokens=MAX_NEW_TOKENS, seed=0, skip_special_tokens=False
    ),
)

stray = capped = 0
with open("rollouts.jsonl", "w") as f:
    for item, g, s in zip(prompts_data, greedy, sampled):
        completions = list(g.outputs) + list(s.outputs)
        stray += sum(has_stray_special_tokens(c.text) for c in completions)
        capped += sum(c.finish_reason == "length" for c in completions)
        record = {
            "source": item["source"],
            "prompt": item["prompt"],
            # responses[0] is the greedy answer
            "responses": [clean_answer(c.text) for c in completions],
            "finish_reasons": [c.finish_reason for c in completions],
        }
        f.write(json.dumps(record) + "\n")

total = len(prompts_data) * (1 + N_SAMPLED)
print(f"Wrote {len(prompts_data)} prompts x {1 + N_SAMPLED} answers to rollouts.jsonl")
print(f"{capped}/{total} answers hit the {MAX_NEW_TOKENS}-token cap; {stray}/{total} contain special tokens")
