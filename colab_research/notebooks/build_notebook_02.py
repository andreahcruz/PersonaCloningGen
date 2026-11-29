"""Builds 02_rags_to_style.ipynb from the (already tested) cells of 01_generate_drafts.ipynb.

Same model, same adapter (checkpoint-250), same panel, seeds, decoding and token cap as the control. The ONLY change:
the prompt gets k style examples in front of Kevin's one-line prompt, chosen by RAGs to Style (cosine to the mean Wegmann
style embedding, computed on the laptop by build_rags_retrieval.py and read from data/rags_retrieval.json).
"""
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
src = json.loads((HERE / "01_generate_drafts.ipynb").read_text(encoding="utf-8"))
by_name = {c["metadata"].get("name"): c for c in src["cells"] if c["cell_type"] == "code"}
RETR_PATH = PKG / "UPLOAD_TO_DRIVE" / "data" / "rags_retrieval.json"
RETR_SHA = hashlib.sha256(RETR_PATH.read_bytes()).hexdigest()

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text, name):
    CELLS.append({"cell_type": "code", "metadata": {"name": name}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


def reuse(name, edits=()):
    text = "".join(by_name[name]["source"])
    for old, new in edits:
        assert text.count(old) == 1, (name, text.count(old), old[:70])
        text = text.replace(old, new, 1)
    code(text, name)


md("""
# RAGs to Style (adapted): checkpoint-250 with style examples in the prompt

Same model and settings as the control (checkpoint-250 adapter, Kevin's 12-title validation panel, seeds 260 and 261,
his decoding settings and token cap). **The only change:** `RAG_K` real Lemkin blogs are put in front of his one-line
prompt. They were chosen by the RAGs to Style rule: rank the train-owned blogs by cosine similarity to the **average
Wegmann style embedding** (done once on the laptop, stored in `data/rags_retrieval.json`).

This is an adapted pilot, not the paper's full result (no Flan-T5 training). The average vector does not depend on the
title, so every title gets the same examples. Validation and test blogs are never used as examples.

**How to run:** Runtime > Change runtime type > GPU, then Runtime > Run all. Needs `data/rags_retrieval.json` in the Drive
folder next to the panel file. Drafts go to `outputs/checkpoint250_rags_k3/` (the name follows k).
""")

code(f'''
# ===== Settings you may change =====
DRIVE_FOLDER = "colab research"
RAG_K = 3                 # number of style examples in front of the prompt (the paper's k)
SKIP_TOP = 0              # skip the first N ranked blogs (the earlier pilot found one blog on top for every title)
EXAMPLE_MAX_WORDS = 600   # each example is cut at a paragraph break near this length (posts have a median of 689 words)
RUN_NAME = None           # leave None to name the run after k
LIMIT_JOBS = None         # set to 2 for a quick trial run; None = all 24 drafts

# ===== Fixed by Kevin's handoff (do not change) =====
ARM = "checkpoint250"
VARIANT = f"rags_k{{RAG_K}}" + (f"_skip{{SKIP_TOP}}" if SKIP_TOP else "")
PANEL_FILE = "FROZEN_DIAGNOSTIC_PANEL.jsonl"
PANEL_SHA256 = "aa7542f30df0132c2250202fac5669b8855df182ec281e81af7613c00ef19344"
RETRIEVAL_FILE = "rags_retrieval.json"
RETRIEVAL_SHA256 = "{RETR_SHA}"
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
assert 1 <= RAG_K <= 5 and 0 <= SKIP_TOP <= 4 and RAG_K + SKIP_TOP <= 10, "RAG_K 1-5, SKIP_TOP 0-4"
''', "settings")

reuse("drive")
reuse("install")
reuse("verify", [(
    '''print("panel file OK:", PANEL_FILE)''',
    '''print("panel file OK:", PANEL_FILE)

# 3. Check the retrieval file (style examples chosen on the laptop).
assert (DATA / RETRIEVAL_FILE).is_file(), f"{RETRIEVAL_FILE} not found in {DATA}"
got = sha256_file(DATA / RETRIEVAL_FILE)
assert got == RETRIEVAL_SHA256, f"retrieval file hash mismatch ({got[:16]}...)"
RETR = json.loads((DATA / RETRIEVAL_FILE).read_text(encoding="utf-8"))
print("retrieval file OK:", RETR["encoder"]["model_id"], "| examples saved:", len(RETR["examples"]))''')])
reuse("panel")
reuse("tokenizer_helper")
reuse("load")

code(r'''
# 5. Generate. One draft at a time, saved to Drive after each one. Re-running the cell resumes where it stopped.
import torch

DRAFTS = OUT / "drafts.jsonl"

ADAPTER_ACTIVE = hasattr(model, "peft_config")
assert ADAPTER_ACTIVE, "this notebook needs the checkpoint-250 adapter. Restart the session and run all again."


def job_id(row, seed):
    return f"{row['id']}|seed{seed}"


def cut_example(text, max_words):
    """Keep whole paragraphs until about max_words (the first paragraph is always kept)."""
    kept, used = [], 0
    for para in text.split("\n"):
        n = len(para.split())
        if kept and used + n > max_words:
            break
        kept.append(para)
        used += n
    return "\n".join(kept).strip()


CHOSEN = RETR["examples"][SKIP_TOP:SKIP_TOP + RAG_K]
assert len(CHOSEN) == RAG_K
EXEMPLAR_IDS = [e["id"] for e in CHOSEN]
EXAMPLES = [cut_example(e["text"], EXAMPLE_MAX_WORDS) for e in CHOSEN]
HEADER = ("Here are real blog posts written by Jason Lemkin. Use them only as a guide to his voice, "
          "and do not reuse their wording or topics.")


def make_prompt(row):
    blocks = "\n\n".join(f"### Example {i + 1}\n{t}" for i, t in enumerate(EXAMPLES))
    return f"{HEADER}\n\n{blocks}\n\n### Task\n{row['prompt']}"      # Kevin's one-line prompt stays last, unchanged


print("style examples:", [(e["id"], len(t.split())) for e, t in zip(CHOSEN, EXAMPLES)], "(blog id, words kept)")

done = set()
if DRAFTS.exists():
    done = {json.loads(line)["id"] for line in open(DRAFTS, encoding="utf-8") if line.strip()}
print(f"{len(done)} of {len(JOBS)} drafts already saved in {DRAFTS}")


def stop_ids(tok):
    ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        ids.add(eot)
    return [i for i in ids if i is not None]


def write_draft(row, seed):
    prompt = make_prompt(row)
    text_in = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)
    enc = tokenizer(text_in, return_tensors="pt", add_special_tokens=False).to(model.device)
    torch.manual_seed(seed)
    started = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                             top_p=TOP_P, repetition_penalty=REPETITION_PENALTY, eos_token_id=stop_ids(tokenizer),
                             pad_token_id=tokenizer.eos_token_id)
    new_ids = out[0][enc["input_ids"].shape[1]:]
    hit_stop = bool(len(new_ids)) and int(new_ids[-1]) in stop_ids(tokenizer)
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return {
        "id": job_id(row, seed), "panel_id": row["id"], "group_id": row["group_id"], "title": row["title"],
        "arm": ARM, "prompt": row["prompt"], "text": text, "words": len(text.split()), "new_tokens": int(len(new_ids)),
        "stop_reason": "eos" if hit_stop else "length_cap",
        "variant": VARIANT, "rag_k": RAG_K, "skip_top": SKIP_TOP, "exemplar_ids": EXEMPLAR_IDS,
        "exemplar_max_words": EXAMPLE_MAX_WORDS, "input_tokens": int(enc["input_ids"].shape[1]),
        "max_new_tokens": MAX_NEW_TOKENS, "seed": seed,
        "temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY,
        "seconds": round(time.time() - started, 1),
        "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION, "adapter_sha256": ADAPTER_SHA256,
        "adapter_active": ADAPTER_ACTIVE,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


for position, (row, seed) in enumerate(JOBS):
    if job_id(row, seed) in done:
        continue
    result = write_draft(row, seed)
    with open(DRAFTS, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        handle.flush()
    print(f"[{position + 1}/{len(JOBS)}] {result['words']} words, {result['new_tokens']} tokens, {result['stop_reason']}, {result['seconds']} s | {row['title'][:55]} (seed {seed})")
print("finished generating")
''', "generate")

code(r'''
# 6. Summary and a manifest that records exactly how the drafts were made.
import statistics
rows = [json.loads(line) for line in open(DRAFTS, encoding="utf-8") if line.strip()]
words = [r["words"] for r in rows]
print(f"{len(rows)} drafts | words min/median/max: {min(words)}/{int(statistics.median(words))}/{max(words)}")
print("stopped at the token cap:", sum(r["stop_reason"] == "length_cap" for r in rows), "of", len(rows))
manifest = {
    "run": RUN, "arm": ARM, "variant": VARIANT, "panel_file": PANEL_FILE, "panel_sha256": PANEL_SHA256,
    "panel_ids": [r["id"] for r in PANEL], "seeds": SEEDS, "n_drafts": len(rows),
    "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY,
                 "max_new_tokens": MAX_NEW_TOKENS},
    "method": "RAGs to Style (adapted): examples chosen by cosine to the mean Wegmann style embedding, put in the prompt",
    "retrieval_file": RETRIEVAL_FILE, "retrieval_sha256": RETRIEVAL_SHA256, "encoder": RETR["encoder"],
    "rag_k": RAG_K, "skip_top": SKIP_TOP, "exemplar_ids": EXEMPLAR_IDS, "exemplar_max_words": EXAMPLE_MAX_WORDS,
    "prompt_wrapper": HEADER + " [examples] ### Task + Kevin's one-line prompt",
    "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION, "adapter_sha256": ADAPTER_SHA256,
    "split_used": "validation only (panel file); the 32-topic test was never read; examples are train-owned blogs",
    "metrics": None,
    "limitations": [
        "Adapted pilot: no Flan-T5 training, encoder sees the first 512 tokens of each blog.",
        "The average style vector does not depend on the title, so every title gets the same examples.",
        "The adapter was trained on one-line prompts; long example prompts are outside its training format.",
        "Transformers/PEFT load, not a replay of the Unsloth training kernel.",
        "Scores are computed afterwards with host_finetune.persona_evaluator (october-2026.v1); none are recorded here.",
        "12 titles x 2 seeds is a development panel, not an independent test."],
}
try:
    import transformers, peft
    manifest["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
except Exception:
    pass
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("saved:", OUT)
print()
print(rows[0]["title"])
print("-" * 60)
print(rows[0]["text"][:1500])
''', "summary")

nb = {"cells": CELLS, "metadata": src["metadata"], "nbformat": 4, "nbformat_minor": 5}
out = HERE / "02_rags_to_style.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", len(CELLS), "cells | retrieval sha256", RETR_SHA[:16])
