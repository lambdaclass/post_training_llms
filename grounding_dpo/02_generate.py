"""Generate five sampled answers per prompt with Qwen3-8B, for the v1 pairs.

Prompts: 1,500 CNN/DailyMail articles to summarize and 1,500 MS MARCO questions to answer
from their passages. Thinking disabled, temperature 0.7, top-p 0.9, 512-token cap.

Usage: python 02_generate.py   # needs the GPU
Writes rollouts.jsonl with {source, prompt, responses}.
"""
import json
from datasets import load_dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
N_PER_SOURCE = 1500

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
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
    tokenizer.apply_chat_template(
        [{"role": "user", "content": item["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    for item in prompts_data
]

llm = LLM(model=MODEL_ID, dtype="bfloat16", max_model_len=4096)
sampling_params = SamplingParams(
    n=5, temperature=0.7, top_p=0.9, max_tokens=512
)

outputs = llm.generate(formatted_prompts, sampling_params)

with open("rollouts.jsonl", "w") as f:
    for item, out in zip(prompts_data, outputs):
        record = {
            "source": item["source"],
            "prompt": item["prompt"],
            "responses": [o.text.strip() for o in out.outputs],
        }
        f.write(json.dumps(record) + "\n")

print(f"Done: {len(prompts_data)} prompts x 5 responses in rollouts.jsonl")

