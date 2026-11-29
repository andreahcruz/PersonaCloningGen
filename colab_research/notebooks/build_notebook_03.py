"""Builds 03_zerostylus.ipynb from the tested cells of 01_generate_drafts.ipynb.

ZeroStylus (adapted) Phase 2 on Colab: rewrite the 24 footer-trimmed checkpoint-250 control drafts, sentence by sentence, with
the matched sentence template and paragraph template (chosen on the laptop by build_zerostylus.py), then refine each
paragraph. No fine-tuning. MODE "direct" is the paper's DirectPrompt baseline (same rewrite, no templates).
"""
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
src = json.loads((HERE / "01_generate_drafts.ipynb").read_text(encoding="utf-8"))
by_name = {c["metadata"].get("name"): c for c in src["cells"] if c["cell_type"] == "code"}
JOBS_PATH = PKG / "UPLOAD_TO_DRIVE" / "data" / "zerostylus_jobs.json"
JOBS_SHA = hashlib.sha256(JOBS_PATH.read_bytes()).hexdigest()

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
# ZeroStylus (adapted): rewrite the control drafts with Lemkin sentence and paragraph templates

Takes the 24 footer-trimmed checkpoint-250 control drafts and rewrites them, **no fine-tuning**:
1. each source sentence is rewritten with its matched **sentence template** (a real Lemkin train sentence) and the
   paragraph's matched **paragraph template** (a real Lemkin train paragraph),
2. each paragraph is then refined for flow (the paper's paragraph-level coherence step).

The templates and the matching were built on the laptop (`build_zerostylus.py`, Wegmann style encoder, DBSCAN) and are read
from `data/zerostylus_jobs.json`; this notebook only runs the language model. Validation and test blogs are never used as
templates. The paper publishes no prompt strings, so the prompts below are ours.

`MODE`: `both` = sentence + paragraph templates | `sentence_only` = the paper's TemplateOnly ablation | `direct` = the paper's
DirectPrompt baseline (rewrite to sound like Lemkin, no templates). Run `both` first, then `direct`.

**How to run:** Runtime > Change runtime type > GPU, then Runtime > Run all. Needs `data/zerostylus_jobs.json` in the Drive
folder. Drafts go to `outputs/<rewriter>_zs2_<mode>/`. First try `LIMIT_JOBS = 2`.
""")

code(f'''
# ===== Settings you may change =====
DRIVE_FOLDER = "colab research"
MODE = "both"             # "both" | "sentence_only" | "direct"
REWRITER = "base"         # "base" = Llama 3.1 8B Instruct, no adapter (default: the adapter was trained on one-line prompts)
                          # "checkpoint250" = same model with the checkpoint-250 adapter
RUN_NAME = None           # leave None to name the run after the rewriter and mode
LIMIT_JOBS = None         # number of DRAFTS to rewrite (set 2 for a trial); None = all 24

# ===== Fixed =====
ARM = REWRITER
VARIANT = f"zs2_{{MODE}}"          # zs2 = second version of the prompts and guards (the first version added content)
PANEL_FILE = "FROZEN_DIAGNOSTIC_PANEL.jsonl"
PANEL_SHA256 = "aa7542f30df0132c2250202fac5669b8855df182ec281e81af7613c00ef19344"
ZS_FILE = "zerostylus_jobs.json"
ZS_SHA256 = "{JOBS_SHA}"
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
# Rewriting must keep names and numbers, so the repetition penalty is switched off (Kevin's 1.15 would push the model
# away from repeating the source words) and the temperature is lowered to 0.4: at 0.7 the first trial added new claims.
TEMPERATURE, TOP_P, REPETITION_PENALTY = 0.4, 0.9, 1.0
assert MODE in ("both", "sentence_only", "direct") and REWRITER in ("base", "checkpoint250")
''', "settings")

reuse("drive")
reuse("install")
reuse("verify", [(
    '''print("panel file OK:", PANEL_FILE)''',
    '''print("panel file OK:", PANEL_FILE)

# 3. Check the template/matching file built on the laptop.
assert (DATA / ZS_FILE).is_file(), f"{ZS_FILE} not found in {DATA}"
got = sha256_file(DATA / ZS_FILE)
assert got == ZS_SHA256, f"zerostylus file hash mismatch ({got[:16]}...)"
ZS = json.loads((DATA / ZS_FILE).read_text(encoding="utf-8"))
print("zerostylus file OK:", len(ZS["jobs"]), "source paragraphs |", len(ZS["sentence_templates"]), "sentence templates |",
      len(ZS["paragraph_templates"]), "paragraph templates")''')])
reuse("tokenizer_helper")
reuse("load")

code(r'''
# 5. Rewrite. One draft at a time, saved to Drive after each one. Re-running the cell resumes where it stopped.
import re
import torch

DRAFTS = OUT / "drafts.jsonl"
ADAPTER_ACTIVE = hasattr(model, "peft_config")
assert ADAPTER_ACTIVE == (REWRITER == "checkpoint250"), (
    f"REWRITER is {REWRITER!r} but the loaded model has adapter={ADAPTER_ACTIVE}. Restart the session and run all again.")

SENT_PROMPT = """Rewrite the sentence below so that it sounds like Jason Lemkin, the SaaS investor and founder of SaaStr.
Keep the meaning, names, numbers and claims exactly. Add no new facts, ideas or examples, and keep it about the same length.
Use the example sentence only as a model for sentence shape and word choice. Do not copy its content.

Example sentence by Jason Lemkin: "{tau_s}"
{para_part}
Sentence to rewrite: "{sentence}"

Return only the rewritten sentence."""
PARA_PART = """
Example paragraph by Jason Lemkin, for the overall shape and flow of the paragraph this sentence sits in: "{tau_p}"
"""
REFINE_PROMPT = """Below is a paragraph assembled from separately rewritten sentences. Fix the transitions, discourse markers and references so it reads as one natural paragraph.
Keep every fact, name and number. Add nothing new, do not repeat any idea, and keep it about the same length.
Use the example paragraph only as a model for structure and flow. Do not copy its content.

Example paragraph by Jason Lemkin: "{tau_p}"

Paragraph to refine:
{paragraph}

Return only the refined paragraph."""
DIRECT_PROMPT = """Rewrite the paragraph below so that it sounds like Jason Lemkin, the SaaS investor and founder of SaaStr.
Keep every fact, name and number. Add nothing new, do not repeat any idea, and keep it about the same length.

Paragraph:
{paragraph}

Return only the rewritten paragraph."""


def stop_ids(tok):
    ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        ids.add(eot)
    return [i for i in ids if i is not None]


def ask(prompt, max_new_tokens):
    text_in = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text_in, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                             repetition_penalty=REPETITION_PENALTY, eos_token_id=stop_ids(tokenizer),
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def clean(text):
    text = text.strip()
    lines = text.split("\n")
    if len(lines) > 1 and re.match(r"(?i)^(here('s| is)|sure|rewritten|refined)", lines[0]):
        text = "\n".join(lines[1:]).strip()
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1].strip()
    return " ".join(text.split())


def usable(new, old, low=0.6, high=1.5):
    """Accept a rewrite only if its length stays close to the original (a little slack for very short sentences)."""
    n, o = len(new.split()), len(old.split())
    return n > 0 and low * o - 2 <= n <= high * o + 3


def cut_words(text, n):
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def rewrite_paragraph(job, stats):
    para = job["text"]
    if not job["rewrite"]:
        return para
    tau_p = cut_words(ZS["paragraph_templates"][str(job["paragraph_template"])]["text"], 110) if MODE != "direct" else None
    if MODE == "direct":
        new = clean(ask(DIRECT_PROMPT.format(paragraph=para), int(len(para.split()) * 2.2) + 60))
        stats["calls"] += 1
        if usable(new, para):
            return new
        stats["fallbacks"] += 1
        return para
    new_sents = []
    for sentence, st in zip(job["sentences"], job["sentence_templates"]):
        tau_s = ZS["sentence_templates"][str(st["cluster"])]["text"]
        part = PARA_PART.format(tau_p=tau_p) if MODE == "both" else ""
        new = clean(ask(SENT_PROMPT.format(tau_s=tau_s, para_part=part, sentence=sentence), int(len(sentence.split()) * 2.5) + 40))
        stats["calls"] += 1
        if "\n" in new or not usable(new, sentence, 0.5, 1.6):
            stats["fallbacks"] += 1
            new = sentence
        new_sents.append(new)
    joined = " ".join(new_sents)
    if MODE == "both":
        refined = clean(ask(REFINE_PROMPT.format(tau_p=tau_p, paragraph=joined), int(len(joined.split()) * 2.0) + 60))
        stats["calls"] += 1
        if usable(refined, joined, 0.7, 1.3) and usable(refined, para, 0.6, 1.5):
            return refined
        stats["fallbacks"] += 1
    return joined


by_draft = {}
for job in ZS["jobs"]:
    by_draft.setdefault(job["draft_id"], []).append(job)
DRAFT_IDS = list(by_draft)[:LIMIT_JOBS] if LIMIT_JOBS else list(by_draft)

done = set()
if DRAFTS.exists():
    done = {json.loads(line)["id"] for line in open(DRAFTS, encoding="utf-8") if line.strip()}
print(f"{len(done)} of {len(DRAFT_IDS)} drafts already saved in {DRAFTS}")

for position, draft_id in enumerate(DRAFT_IDS):
    if draft_id in done:
        continue
    meta = ZS["source_meta"][draft_id]
    torch.manual_seed(meta["seed"])
    stats = {"calls": 0, "fallbacks": 0}
    started = time.time()
    text = "\n".join(rewrite_paragraph(job, stats) for job in by_draft[draft_id])
    row = {
        "id": draft_id, "panel_id": meta["panel_id"], "group_id": meta["group_id"], "title": meta["title"],
        "arm": VARIANT, "prompt": "ZeroStylus rewrite of the trimmed checkpoint-250 control draft", "text": text,
        "words": len(text.split()), "source_words": meta["source_words"], "stop_reason": "rewrite_complete",
        "variant": VARIANT, "mode": MODE, "rewriter": REWRITER, "seed": meta["seed"], "llm_calls": stats["calls"],
        "fallbacks": stats["fallbacks"], "temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY,
        "seconds": round(time.time() - started, 1), "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION,
        "adapter_sha256": ADAPTER_SHA256 if REWRITER == "checkpoint250" else None, "adapter_active": ADAPTER_ACTIVE,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(DRAFTS, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
    print(f"[{position + 1}/{len(DRAFT_IDS)}] {row['source_words']} -> {row['words']} words, {stats['calls']} calls, "
          f"{stats['fallbacks']} kept as source, {row['seconds']} s | {meta['title'][:50]} (seed {meta['seed']})")
print("finished rewriting")
''', "generate")

code(r'''
# 6. Summary and a manifest that records exactly how the drafts were made.
import statistics
rows = [json.loads(line) for line in open(DRAFTS, encoding="utf-8") if line.strip()]
print(f"{len(rows)} drafts | words min/median/max: {min(r['words'] for r in rows)}/"
      f"{int(statistics.median(r['words'] for r in rows))}/{max(r['words'] for r in rows)}"
      f" | source median {int(statistics.median(r['source_words'] for r in rows))}")
print("LLM calls:", sum(r["llm_calls"] for r in rows), "| outputs kept as the source text:", sum(r["fallbacks"] for r in rows))
manifest = {
    "run": RUN, "mode": MODE, "rewriter": REWRITER, "variant": VARIANT, "n_drafts": len(rows),
    "method": "ZeroStylus (adapted): sentence + paragraph template repositories from train blogs; no fine-tuning",
    "zerostylus_file": ZS_FILE, "zerostylus_sha256": ZS_SHA256, "params": ZS["params"], "encoder": ZS["encoder"],
    "source_drafts": ZS["source_drafts"],
    "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY},
    "prompts": {"sentence": SENT_PROMPT, "paragraph_part": PARA_PART, "refine": REFINE_PROMPT, "direct": DIRECT_PROMPT},
    "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION,
    "adapter_sha256": ADAPTER_SHA256 if REWRITER == "checkpoint250" else None,
    "split_used": "validation drafts only (panel file); templates come from train blogs; the 32-topic test was never read",
    "metrics": None,
    "limitations": [
        "Adapted: Wegmann style encoder instead of GPT-4o / DeepSeek-R1, our own prompts (the paper publishes none).",
        "The rewritten text inherits the content of the control draft; this tests style transfer, not generation from a title.",
        "Repetition penalty 1.0 and temperature 0.4 here (Kevin's panel uses 1.15 and 0.7); version 1 at 0.7 added new claims and grew the drafts by about 45%.",
        "Rewrites that change a sentence by more than 0.5x-1.6x (or a paragraph by more than 0.6x-1.5x) are replaced by the source text; the count is logged per draft.",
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
out = HERE / "03_zerostylus.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", len(CELLS), "cells | jobs sha256", JOBS_SHA[:16])
