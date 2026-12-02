"""Build the v3 training prompts: specific questions over documents from many domains.

v2 trained on long summaries of government reports with one fixed prompt format, while
FACTS Grounding asks specific questions about medical, legal, financial, technical and
retail documents, with hundreds of different instruction formats. This script builds
prompts that look like the test without using any FACTS document or question:

  - documents and questions from RAGBench (12 sub-datasets) and neural-bridge/rag-dataset-12000
  - 16 hand-written instruction formats, assigned in rotation
  - a single user turn, like the evaluation
  - documents cut to MAX_DOC_TOKENS so a prompt and its answer fit the DPO context

Usage: python 14_build_v3_prompts.py
Writes v3/prompts.jsonl. 5% of each source is marked `"split": "dev"` and never trained on.
"""
import json
import os
import random

from datasets import load_dataset
from transformers import AutoTokenizer

SEED = 0
MAX_DOC_TOKENS = 6000
MIN_DOC_TOKENS = 150
DEV_FRACTION = 0.05
OUT_FILE = "v3/prompts.jsonl"

# How many prompts to take from each source. Long-answer and long-document sources
# get more weight than short factoid ones.
RAGBENCH = {
    "cuad": 600,  # legal: contracts
    "techqa": 600,  # technology: support documents
    "expertqa": 600,  # expert questions, many fields
    "delucionqa": 500,  # customer support: car manual
    "emanual": 400,  # customer support: TV manual
    "covidqa": 500,  # medicine
    "pubmedqa": 600,  # medicine
    "finqa": 500,  # finance: reports with tables
    "tatqa": 300,  # finance: reports with tables
    "hagrid": 300,  # general knowledge
    "hotpotqa": 300,  # general knowledge
    "msmarco": 300,  # web search
}
NEURAL_BRIDGE = 500  # web pages

TEMPLATES = [
    "Answer the question using only the information in the document below. Do not use any outside knowledge.\n\nDocument:\n{document}\n\nQuestion: {question}",
    "{question}\n\nBase your answer strictly on the following text. If the text does not contain the answer, say so.\n\n---\n{document}\n---",
    "You are an assistant that answers questions about a provided context. Use only facts stated in the context; do not add information from elsewhere.\n\n<context>\n{document}\n</context>\n\n<question>\n{question}\n</question>",
    "[TEXT]\n{document}\n\n[QUESTION]\n{question}\n\n[INSTRUCTIONS]\nRespond using only the text above. Do not rely on prior knowledge or make assumptions beyond what the text states.",
    'Read the passage and respond to the request that follows. Everything in your response must be supported by the passage.\n\nPassage:\n"""\n{document}\n"""\n\nRequest: {question}',
    "Use the reference material to answer. Only include claims that the reference material directly supports.\n\nREFERENCE MATERIAL\n==================\n{document}\n==================\n\nQUESTION\n{question}",
    "{document}\n\nGiven only the information above, answer the following: {question}",
    "Context document:\n{document}\n\nUser request:\n{question}\n\nIn your answer, refer only to the context document. Do not employ any outside knowledge.",
    "Task: answer the user's question with information found exclusively in the source text. No external facts, no speculation.\n\nSource text:\n{document}\n\nUser's question:\n{question}",
    "Below is a document, followed by a question about it. Write a helpful, complete answer that draws only on the document.\n\n### Document\n{document}\n\n### Question\n{question}",
    "Question: {question}\n\nYou must answer from the article below and nothing else. Do not bring in facts that the article does not state.\n\nArticle:\n{document}",
    "You will be given a text and a query. Answer the query in your own words, but make sure every statement can be verified in the text.\n\nText: {document}\n\nQuery: {question}",
    "Rely solely on the provided information to respond. If something is not covered there, do not guess.\n\nProvided information:\n{document}\n\n{question}",
    "SYSTEM INSTRUCTION: Respond only with information drawn from the context block. Do not use your own knowledge.\n\nCONTEXT BLOCK:\n{document}\n\nUSER QUERY: {question}",
    "Here is some background material:\n\n{document}\n\nUsing only this material, respond to the following. Explain your answer clearly.\n\n{question}",
    "Answer in a clear and organized way, using only what the document says.\n\nDocument\n--------\n{document}\n\nQuestion\n--------\n{question}",
]

rng = random.Random(SEED)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")


def candidates(source: str):
    """Yield (question, document) for a source, in a fixed shuffled order."""
    if source == "neural-bridge":
        ds = load_dataset("neural-bridge/rag-dataset-12000", split="train")
        rows = [(r["question"], r["context"]) for r in ds]
    else:
        ds = load_dataset("rungalileo/ragbench", source, split="train")
        rows = [(r["question"], "\n\n".join(r["documents"])) for r in ds]
    random.Random(f"{SEED}-{source}").shuffle(rows)
    return rows


records = []
for source, wanted in {**RAGBENCH, "neural-bridge": NEURAL_BRIDGE}.items():
    taken, seen = [], set()
    for question, document in candidates(source):
        if len(taken) == wanted:
            break
        question, document = (question or "").strip(), (document or "").strip()
        if not question or (question, document[:200]) in seen:
            continue
        ids = tokenizer.encode(document, add_special_tokens=False)
        if len(ids) < MIN_DOC_TOKENS:
            continue
        truncated = len(ids) > MAX_DOC_TOKENS
        if truncated:
            document = tokenizer.decode(ids[:MAX_DOC_TOKENS], skip_special_tokens=True)
        seen.add((question, document[:200]))
        taken.append({"source": source, "question": question, "document": document, "truncated": truncated})
    n_dev = round(DEV_FRACTION * len(taken))
    for k, rec in enumerate(taken):
        rec["split"] = "dev" if k < n_dev else "train"
    print(f"{source}: {len(taken)} prompts ({n_dev} dev)")
    records.extend(taken)

rng.shuffle(records)
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
with open(OUT_FILE, "w") as f:
    for k, rec in enumerate(records):
        template_id = k % len(TEMPLATES)
        rec = {
            "id": f"v3-{k:05d}",
            "template_id": template_id,
            "prompt": TEMPLATES[template_id].replace("{document}", rec["document"]).replace("{question}", rec["question"]),
            **rec,
        }
        f.write(json.dumps(rec) + "\n")

print(f"Wrote {len(records)} prompts to {OUT_FILE}")
