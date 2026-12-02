"""Shared settings and helpers for the Inkling 2 Mini pipeline.

Imports only the standard library, so both environments can use it (the training
one with Unsloth and the generation one with vLLM; see setup_env.sh).

Everything Inkling-specific lives here. The reasons are in README.md, section
"What changes with respect to Qwen3-8B".
"""
import os
import re

# The released checkpoint: attention in bf16, routed experts in NVFP4 / MXFP8 (20 GB).
# `unsloth/Inkling-2-Mini` mirrors `thinkingmachines/Inkling-2-Mini` with identical
# weights; using the mirror lets vLLM and the merge step share one download.
BASE_MODEL = os.environ.get("INKLING_BASE_MODEL", "unsloth/Inkling-2-Mini")
# The bitsandbytes NF4 build that Unsloth trains on (15.6 GB download, 14.5 GiB loaded).
TRAIN_MODEL = os.environ.get("INKLING_TRAIN_MODEL", "unsloth/Inkling-2-Mini-unsloth-bnb-4bit")

SYSTEM_PROMPT = "In your answer, refer only to the context document. Do not employ any outside knowledge."

# Inkling 2 has no switch that turns reasoning off. `enable_thinking` (the Qwen3 kwarg)
# is ignored without a warning and leaves the effort at its default of 0.9, and even
# `reasoning_effort="none"` still produces a thinking message. We therefore set the
# lowest effort and open the answer message ourselves, so generation starts directly
# in the answer. This is also the exact token sequence DPO trains on (see 05_train_dpo.py).
REASONING_EFFORT = "none"
CHAT_TEMPLATE_KWARGS = {"reasoning_effort": REASONING_EFFORT}
EFFORT_MARKER = "Thinking effort level: 0<|end_message|>"
MODEL_TURN = "<|message_model|>"
ANSWER_PREFILL = "<|content_text|>"
END_MESSAGE = "<|end_message|>"
SPECIAL_TOKEN = re.compile(r"<\|[A-Za-z0-9_]+\|>")


def render_prompt(tokenizer, messages: list) -> str:
    """Chat-formatted prompt that ends where the answer text begins.

    The model turn is appended here instead of through `add_generation_prompt`: the
    original chat template has no such branch (only Unsloth's copy of it does), so
    this gives the same string with either tokenizer.
    """
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, **CHAT_TEMPLATE_KWARGS
    )
    if EFFORT_MARKER not in text:
        raise RuntimeError("The chat template did not apply reasoning_effort; refusing to continue.")
    return text + MODEL_TURN + ANSWER_PREFILL


def clean_answer(raw: str) -> str:
    """Answer text from a completion generated after `render_prompt` with
    `skip_special_tokens=False`: everything up to the end of the answer message."""
    return raw.split(END_MESSAGE, 1)[0].strip()


def has_stray_special_tokens(raw: str) -> bool:
    """True if the answer message itself contains special tokens (a thinking block, a
    tool call...). It should not happen with the prefill; callers count it."""
    return bool(SPECIAL_TOKEN.search(raw.split(END_MESSAGE, 1)[0]))


def visit_labels(text_config) -> list:
    """One label per layer application, in execution order.

    Inkling 2 Mini has 24 decoder layers, but layers 6-17 run three times with shared
    weights, so a token goes through 48 layer applications ("visits"). With
    `output_hidden_states=True` the model returns 49 tensors: the embeddings followed
    by the output of each visit, so the hidden state of visit `v` is `hidden_states[v + 1]`.
    """
    start, end = text_config.loop_layer_index_start, text_config.loop_layer_index_end
    passes, layers = text_config.loop_num_passes, text_config.num_hidden_layers
    labels = [f"L{i}" for i in range(start)]
    labels += [f"L{i}/pass{p + 1}" for p in range(passes) for i in range(start, end)]
    labels += [f"L{i}" for i in range(end, layers)]
    assert len(labels) == text_config.total_num_hidden_layers
    return labels


def load_train_model(max_seq_length: int):
    """Load the 4-bit model through Unsloth. Returns (model, processor).

    Plain transformers + bitsandbytes is not an option: bitsandbytes only quantizes
    `nn.Linear`, the 128 routed experts are 3D parameters and stay in bf16, and it
    quantizes the loop message gates, which corrupts the forward pass. Unsloth
    quantizes the experts and keeps the gates in 16-bit.
    """
    from unsloth import FastModel

    model, processor = FastModel.from_pretrained(
        model_name=TRAIN_MODEL,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    return model, processor


def response_activations(model, tokenizer, prompt_text: str, response: str, max_length: int):
    """Mean hidden state over the response tokens at every visit.

    Returns a float32 tensor [n_visits, hidden_size] on CPU. The model reads the
    response in one forward pass and generates nothing.
    """
    import torch

    prompt_len = len(tokenizer(prompt_text, add_special_tokens=False).input_ids)
    inputs = tokenizer(
        prompt_text + response,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    ).to(model.device)
    start = min(prompt_len, inputs.input_ids.shape[1] - 1)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    # hidden_states[0] is the embedding output; the rest are the 48 visits.
    return torch.stack([h[0, start:].float().mean(dim=0) for h in outputs.hidden_states[1:]]).cpu()
