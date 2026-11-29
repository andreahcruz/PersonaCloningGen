"""Builds 04_apr_pilot.ipynb from the tested cells of 01_generate_drafts.ipynb.

APR (authorial perspective reframing) paraphrase-only pilot: Llama 3.1 8B Instruct (no adapter) paraphrases train-owned
articles into third-person text with Kevin's transcribed CharacterBot Table 14 prompt. No fine-tuning. The paraphrases are
scored afterwards on the laptop (score_apr.py) and checked for attribution errors by hand.
"""
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
src = json.loads((HERE / "01_generate_drafts.ipynb").read_text(encoding="utf-8"))
by_name = {c["metadata"].get("name"): c for c in src["cells"] if c["cell_type"] == "code"}
ART_PATH = PKG / "UPLOAD_TO_DRIVE" / "data" / "apr_articles.json"
ART_SHA = hashlib.sha256(ART_PATH.read_bytes()).hexdigest()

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
# APR pilot: third-person attributed paraphrases of Lemkin's train articles

Paraphrases `N` train-owned Lemkin articles into **third-person text with explicit attribution** ("Jason Lemkin said ...")
using Kevin's transcribed CharacterBot Table 14 prompt (`apr_prompt.py`, English-adapted, loaded verbatim from
`data/apr_articles.json` and checked by hash). The model is Llama 3.1 8B Instruct **without** the adapter. **No fine-tuning.**

APR is a data transform, not a model: this pilot only asks "what do the paraphrases look like and do they keep attribution
right". The paraphrases are scored on the laptop against the untransformed articles, and attribution is checked by hand
(especially the quote-heavy articles, where a guest's claim could be moved onto Lemkin). Only train-owned articles are used;
validation and test blogs are never read.

**How to run:** Runtime > Change runtime type > GPU, then Runtime > Run all. Needs `data/apr_articles.json` in the Drive
folder. Drafts go to `outputs/base_apr_paraphrases/`. First try `LIMIT_JOBS = 2`.
""")

code(f'''
# ===== Settings you may change =====
DRIVE_FOLDER = "colab research"
RUN_NAME = None           # leave None to use "base_apr_paraphrases"
LIMIT_JOBS = None         # number of ARTICLES to paraphrase (set 2 for a trial); None = all 30

# ===== Fixed =====
ARM = "base"              # Llama 3.1 8B Instruct, no adapter
VARIANT = "apr_paraphrases"
PANEL_FILE = "FROZEN_DIAGNOSTIC_PANEL.jsonl"      # only checked so the Drive folder is the expected one
PANEL_SHA256 = "aa7542f30df0132c2250202fac5669b8855df182ec281e81af7613c00ef19344"
APR_FILE = "apr_articles.json"
APR_SHA256 = "{ART_SHA}"
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
# A paraphrase must keep names and numbers: repetition penalty off, low temperature (our choice, not Kevin's panel values).
TEMPERATURE, TOP_P, REPETITION_PENALTY, SEED = 0.3, 0.9, 1.0, 260
''', "settings")

reuse("drive")
reuse("install")
reuse("verify", [(
    '''print("panel file OK:", PANEL_FILE)''',
    '''print("panel file OK:", PANEL_FILE)

# 3. Check the article list built on the laptop and Kevin's prompt inside it.
assert (DATA / APR_FILE).is_file(), f"{APR_FILE} not found in {DATA}"
got = sha256_file(DATA / APR_FILE)
assert got == APR_SHA256, f"apr articles hash mismatch ({got[:16]}...)"
APR = json.loads((DATA / APR_FILE).read_text(encoding="utf-8"))
assert hashlib.sha256(APR["prompt"].encode("utf-8")).hexdigest() == APR["prompt_sha256"], "APR prompt was changed"
print("apr file OK:", len(APR["articles"]), "train articles | prompt sha256", APR["prompt_sha256"][:16], "...")''')])
reuse("tokenizer_helper")
reuse("load")

code(r'''
# 5. Paraphrase. One article at a time, saved to Drive after each one. Re-running the cell resumes where it stopped.
import torch

DRAFTS = OUT / "drafts.jsonl"
ADAPTER_ACTIVE = hasattr(model, "peft_config")
assert not ADAPTER_ACTIVE, "APR paraphrases must come from the base model without the adapter. Restart the session and run all again."
APR_PROMPT = APR["prompt"]
ARTICLES = APR["articles"][:LIMIT_JOBS] if LIMIT_JOBS else APR["articles"]
assert all(a["id"].startswith("blog:") for a in ARTICLES)


def stop_ids(tok):
    ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        ids.add(eot)
    return [i for i in ids if i is not None]


def paraphrase(article):
    prompt = APR_PROMPT.format(article=article["article"])
    text_in = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text_in, return_tensors="pt", add_special_tokens=False).to(model.device)
    max_new = min(2008, int(article["words"] * 2.2) + 120)
    torch.manual_seed(SEED)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                             repetition_penalty=REPETITION_PENALTY, eos_token_id=stop_ids(tokenizer),
                             pad_token_id=tokenizer.eos_token_id)
    new_ids = out[0][enc["input_ids"].shape[1]:]
    hit_stop = bool(len(new_ids)) and int(new_ids[-1]) in stop_ids(tokenizer)
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), int(len(new_ids)), max_new, hit_stop


done = set()
if DRAFTS.exists():
    done = {json.loads(line)["id"] for line in open(DRAFTS, encoding="utf-8") if line.strip()}
print(f"{len(done)} of {len(ARTICLES)} articles already paraphrased in {DRAFTS}")

for position, art in enumerate(ARTICLES):
    if art["id"] in done:
        continue
    started = time.time()
    text, n_new, max_new, hit_stop = paraphrase(art)
    row = {
        "id": art["id"], "group_id": art["group_id"], "title": art["title"], "stratum": art["stratum"],
        "quote_heavy": art["quote_heavy"], "arm": VARIANT, "text": text, "words": len(text.split()),
        "source_words": art["words"], "new_tokens": n_new, "max_new_tokens": max_new,
        "stop_reason": "eos" if hit_stop else "length_cap", "seed": SEED,
        "temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY,
        "prompt_sha256": APR["prompt_sha256"], "seconds": round(time.time() - started, 1),
        "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION, "adapter_active": ADAPTER_ACTIVE,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(DRAFTS, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
    print(f"[{position + 1}/{len(ARTICLES)}] {art['words']} -> {row['words']} words, {n_new} tokens, {row['stop_reason']}, "
          f"{row['seconds']} s{' (quote-heavy)' if art['quote_heavy'] else ''} | {art['title'][:50]}")
print("finished paraphrasing")
''', "generate")

code(r'''
# 6. Summary and a manifest that records exactly how the paraphrases were made.
import statistics
rows = [json.loads(line) for line in open(DRAFTS, encoding="utf-8") if line.strip()]
print(f"{len(rows)} paraphrases | words out/in median: {int(statistics.median(r['words'] for r in rows))}/"
      f"{int(statistics.median(r['source_words'] for r in rows))} | stopped at the token cap: "
      f"{sum(r['stop_reason'] == 'length_cap' for r in rows)}")
print("mentions of 'Jason Lemkin' per paraphrase (median):", int(statistics.median(r['text'].count('Jason Lemkin') for r in rows)))
manifest = {
    "run": RUN, "variant": VARIANT, "n_articles": len(rows),
    "method": "APR paraphrase-only pilot (CharacterBot Table 14 prompt, English-adapted by Kevin); no fine-tuning",
    "apr_file": APR_FILE, "apr_sha256": APR_SHA256, "prompt_sha256": APR["prompt_sha256"], "selection": APR["selection"],
    "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY, "seed": SEED},
    "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION, "adapter": None,
    "split_used": "train-owned articles only; validation and test blogs were never read",
    "metrics": None,
    "limitations": [
        "Paraphrase-only: no SFT, so this does not test whether APR training helps the model.",
        "Prompt is Kevin's English adaptation, not the Chinese Table 14 as printed.",
        "Decoding (temperature 0.3, no repetition penalty) is our choice; the paper gives none for this model.",
        "Attribution must be checked by hand; the paraphrases are not perspective labels until reviewed.",
        "Scores are computed afterwards with host_finetune.persona_evaluator (october-2026.v1); none are recorded here."],
}
try:
    import transformers
    manifest["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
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
out = HERE / "04_apr_pilot.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", len(CELLS), "cells | apr sha256", ART_SHA[:16])
