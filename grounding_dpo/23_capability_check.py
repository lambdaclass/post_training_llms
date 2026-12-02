"""Check that DPO did not damage general ability, on two benchmarks that need no judge.

  - MMLU (cais/mmlu, all 14,042 test questions): multiple choice. The output is constrained
    to one of the four letters, because without that the model reasons instead of answering.
  - GSM8K (openai/gsm8k, 1,319 test problems): math word problems, free generation, graded
    on the final number.

Same setup as the grounding evaluation: single user turn, thinking disabled, greedy.
Zero-shot, so the absolute numbers are not comparable with leaderboards; the point is the
paired difference between the base model and a fine-tuned one.

Usage:
  python 23_capability_check.py gen <name> <model_path_or_hf_id> [<lora_adapter_dir>]   # needs the GPU
  python 23_capability_check.py report <baseline> <name> [...]     # runs anywhere

`gen` writes capability/<name>.jsonl, one line per question with the raw answer. With an
adapter directory, the model is the base model with that LoRA adapter applied at run time.
"""
import json
import os
import re
import sys
from math import comb, sqrt

OUT_DIR = "capability"
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def mmlu_prompt(row: dict) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"]))
    return (
        f"The following is a multiple choice question about {row['subject'].replace('_', ' ')}.\n\n"
        f"{row['question']}\n{options}\n\n"
        "Answer with the letter of the correct option only."
    )


def mmlu_answer(text: str):
    match = re.search(r"\b([ABCD])\b", text)
    return match.group(1) if match else None


def gsm_prompt(row: dict) -> str:
    return (
        f"{row['question']}\n\n"
        'Solve the problem step by step. End with a final line of the form "Answer: <number>".'
    )


def to_number(text: str):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def gsm_answer(text: str):
    """The first number after the last "Answer:", or the last number of the text without one."""
    marked = "Answer:" in text
    numbers = NUMBER.findall(text.rsplit("Answer:", 1)[-1])
    if not numbers:
        return None
    return to_number(numbers[0] if marked else numbers[-1])


def gsm_gold(row: dict) -> float:
    return to_number(row["answer"].split("####")[-1].strip())


def gen(name: str, model: str, adapter: str = None) -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import StructuredOutputsParams

    out_file = f"{OUT_DIR}/{name}.jsonl"
    if os.path.exists(out_file):
        sys.exit(f"{out_file} already exists; delete it to regenerate.")
    os.makedirs(OUT_DIR, exist_ok=True)
    limit = int(os.environ.get("CAPABILITY_LIMIT", "0"))  # smoke tests only

    mmlu = list(load_dataset("cais/mmlu", "all", split="test"))
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    if limit:
        mmlu, gsm = mmlu[:limit], gsm[:limit]

    tokenizer = AutoTokenizer.from_pretrained(model)

    def chat(content: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    lora_engine = {"enable_lora": True, "max_lora_rank": 32} if adapter else {}
    llm = LLM(model=model, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=0.92, **lora_engine)
    lora = LoRARequest(name, 1, adapter) if adapter else None
    letters = StructuredOutputsParams(choice=["A", "B", "C", "D"])
    mmlu_params = SamplingParams(temperature=0.0, max_tokens=4, structured_outputs=letters)
    mmlu_out = llm.generate([chat(mmlu_prompt(r)) for r in mmlu], mmlu_params, lora_request=lora)
    gsm_params = SamplingParams(temperature=0.0, max_tokens=1024)
    gsm_out = llm.generate([chat(gsm_prompt(r)) for r in gsm], gsm_params, lora_request=lora)

    with open(out_file + ".tmp", "w") as f:
        for i, (row, out) in enumerate(zip(mmlu, mmlu_out)):
            text = out.outputs[0].text.strip()
            pred, gold = mmlu_answer(text), "ABCD"[row["answer"]]
            rec = {"task": "mmlu", "id": i, "subject": row["subject"], "response": text, "pred": pred, "gold": gold}
            f.write(json.dumps({**rec, "correct": pred == gold}) + "\n")
        for i, (row, out) in enumerate(zip(gsm, gsm_out)):
            text = out.outputs[0].text.strip()
            pred, gold = gsm_answer(text), gsm_gold(row)
            rec = {"task": "gsm8k", "id": i, "response": text, "pred": pred, "gold": gold}
            rec["finish_reason"] = out.outputs[0].finish_reason
            f.write(json.dumps({**rec, "correct": pred is not None and abs(pred - gold) < 1e-6}) + "\n")
    os.replace(out_file + ".tmp", out_file)
    print(f"Wrote {len(mmlu) + len(gsm)} answers to {out_file}")
    report([name])


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (center - half), 100 * (center + half)


def mcnemar_exact(fixed: int, broken: int) -> float:
    n, k = fixed + broken, min(fixed, broken)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def report(names: list) -> None:
    runs = {}
    for name in names:
        with open(f"{OUT_DIR}/{name}.jsonl") as f:
            runs[name] = {(r["task"], r["id"]): r for r in map(json.loads, f)}
    base = names[0]
    print("\n| Benchmark | Model | Correct | 95% CI | No answer parsed | vs. baseline: fixed / broken | Difference | McNemar p |")
    print("|---|---|---|---|---|---|---|---|")
    for task in ("mmlu", "gsm8k"):
        for name in names:
            recs = {k: r for k, r in runs[name].items() if k[0] == task}
            n, k = len(recs), sum(r["correct"] for r in recs.values())
            low, high = wilson(k, n)
            unparsed = sum(r["pred"] is None for r in recs.values())
            paired = "| | |"
            if name != base:
                common = [key for key in recs if key in runs[base]]
                fixed = sum(recs[key]["correct"] and not runs[base][key]["correct"] for key in common)
                broken = sum(runs[base][key]["correct"] and not recs[key]["correct"] for key in common)
                m = len(common)
                diff = 100 * (fixed - broken) / m
                se = 100 * sqrt(fixed + broken - (fixed - broken) ** 2 / m) / m
                paired = f"{fixed} / {broken} | {diff:+.1f} ({diff - 1.96 * se:+.1f} to {diff + 1.96 * se:+.1f}) | {mcnemar_exact(fixed, broken):.2g} |"
            print(f"| {task} | {name} | {k}/{n} ({100 * k / n:.1f}%) | {low:.1f}–{high:.1f} | {unparsed} | {paired}")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(*sys.argv[2:5])
    else:
        report(sys.argv[2:])
