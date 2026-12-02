"""Check the facts about Inkling 2 Mini that the rest of the pipeline depends on.

Run it once in the training environment after setup_env.sh, and again after any
change to the pinned versions. Each check fails loudly, because the failures it
guards against are silent ones (a chat-template kwarg that is ignored, a hidden
state taken from the wrong place).

Usage: python 00_check_env.py
"""
import unsloth  # noqa: F401  (must be imported before transformers)
import time

import torch

from common import (
    ANSWER_PREFILL,
    END_MESSAGE,
    MODEL_TURN,
    SYSTEM_PROMPT,
    clean_answer,
    has_stray_special_tokens,
    load_train_model,
    render_prompt,
    response_activations,
    visit_labels,
)

model, processor = load_train_model(max_seq_length=4096)
tokenizer = processor.tokenizer
print(f"Loaded {type(model).__name__}: {torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU")

# 1. The chat template applies reasoning_effort and the prompt ends in the answer prefill.
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {
        "role": "user",
        "content": (
            "Context document:\nThe Riverbend Water Authority replaced 14 miles of cast-iron mains in 2021 at a "
            "cost of $9.2 million. Leak reports fell from 310 in 2020 to 198 in 2022.\n\n"
            "User request:\nSummarize the program and its results."
        ),
    },
]
prompt = render_prompt(tokenizer, messages)
assert prompt.endswith(END_MESSAGE + MODEL_TURN + ANSWER_PREFILL), prompt[-80:]

# 2. `enable_thinking=False` does nothing here: flag it so nobody ports it from the Qwen scripts.
ignored = processor.apply_chat_template(messages, tokenize=False, enable_thinking=False)
assert "Thinking effort level: 0.9" in ignored, "enable_thinking is no longer ignored; revisit common.py"

# 3. Training and generation see the same tokens: the prompt is a prefix of prompt + answer
#    as the chat template renders it for DPO.
with_answer = processor.apply_chat_template(
    messages + [{"role": "assistant", "content": "ANSWER"}], tokenize=False, reasoning_effort="none"
)
assert with_answer.startswith(prompt + "ANSWER" + END_MESSAGE), with_answer[-120:]

# 4. With the prefill the model answers directly, with no thinking message.
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
start = time.time()
output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
new_tokens = output[0][inputs.input_ids.shape[1] :]
raw = tokenizer.decode(new_tokens, skip_special_tokens=False)
assert not has_stray_special_tokens(raw), raw
assert END_MESSAGE in raw, f"answer did not finish in 160 tokens: {raw!r}"
print(f"Answer ({len(new_tokens) / (time.time() - start):.1f} tok/s with transformers): {clean_answer(raw)!r}")

# 5. Hidden states: embeddings + one tensor per layer visit, and the loop passes differ.
text_config = model.config.get_text_config()
labels = visit_labels(text_config)
acts = response_activations(model, tokenizer, prompt, clean_answer(raw), max_length=4096)
assert acts.shape == (len(labels), text_config.hidden_size), acts.shape
loop_start = text_config.loop_layer_index_start
loop_len = text_config.loop_layer_index_end - loop_start
first, last = acts[loop_start], acts[loop_start + (text_config.loop_num_passes - 1) * loop_len]
cosine = torch.cosine_similarity(first, last, dim=0).item()
assert cosine < 0.999, "the loop passes return identical states; the visit order assumption is wrong"
print(f"Hidden states: {len(labels)} visits x {acts.shape[1]} dims; cos({labels[loop_start]}, last pass) = {cosine:.3f}")
print("All checks passed.")
