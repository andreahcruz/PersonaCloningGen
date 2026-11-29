"""Runs notebook 03's own code cells on the CPU with a tiny random Llama (no GPU): file hash check, prompt wording per mode,
templates inserted into the prompts, source text kept when a rewrite is unusable, drafts file, resume, manifest.
Usage: python -X utf8 selftest_03.py
"""
import json
import pathlib
import shutil
import tempfile

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
nb = json.loads((HERE / "03_zerostylus.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest03_drive_"))
shutil.copytree(PKG / "UPLOAD_TO_DRIVE" / "data", tmp / "data")
shutil.copytree(PKG / "colab_research" / "local_bundles" / "checkpoint-250", tmp / "checkpoint-250")

ns = {"ROOT": tmp}
exec(cells["settings"], ns)
assert ns["MODE"] == "both" and ns["REWRITER"] == "base" and ns["VARIANT"] == "zs2_both" and ns["REPETITION_PENALTY"] == 1.0 and ns["TEMPERATURE"] == 0.4
exec(cells["drive"], ns)
exec(cells["verify"], ns)
assert len(ns["ZS"]["jobs"]) == 1113 and len(ns["ZS"]["source_meta"]) == 24

bad = tmp / "data" / "zerostylus_jobs.json"
good_text = bad.read_text(encoding="utf-8")
bad.write_text(good_text.replace("Wegmann", "Wegmanx", 1), encoding="utf-8")
try:
    exec(cells["verify"], dict(ns))
    raise SystemExit("hash check failed to refuse a changed file")
except AssertionError as err:
    assert "hash mismatch" in str(err)
bad.write_text(good_text, encoding="utf-8")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

exec(cells["tokenizer_helper"], ns)
tok = ns["load_tokenizer"](tmp / "checkpoint-250")
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=2, max_position_embeddings=8192, bos_token_id=tok.bos_token_id,
                  eos_token_id=tok.eos_token_id)
torch.manual_seed(0)
model = LlamaForCausalLM(cfg).eval()
ns.update(model=model, tokenizer=tok, torch=torch, RUN="selftest", OUT=tmp / "outputs" / "selftest", LIMIT_JOBS=2)
ns["OUT"].mkdir(parents=True)

# Record every prompt the notebook sends, and make the model answer deterministically so we can test the plumbing.
seen = []
import types
exec(cells["generate"].split("by_draft = {}")[0], ns)          # defines the prompts and helpers only
real_ask = ns["ask"]
ns["ask"] = lambda prompt, n: (seen.append(prompt), "")[1]       # empty answer -> must fall back to the source text
job = next(j for j in ns["ZS"]["jobs"] if j["rewrite"])
stats = {"calls": 0, "fallbacks": 0}
out = ns["rewrite_paragraph"](job, stats)
assert out == " ".join(job["sentences"]) or out == job["text"], (out, job["text"])
assert stats["fallbacks"] >= len(job["sentences"]), stats                 # every empty answer kept the source text
sent_prompt, refine = seen[0], seen[-1]
tau_s = ns["ZS"]["sentence_templates"][str(job["sentence_templates"][0]["cluster"])]["text"]
tau_p = ns["ZS"]["paragraph_templates"][str(job["paragraph_template"])]["text"].split()[0]
assert tau_s in sent_prompt and tau_p in sent_prompt and job["sentences"][0] in sent_prompt, "templates missing in 'both' prompt"
assert "Example paragraph by Jason Lemkin" in refine and job["text"].split()[0] in refine
assert "Do not copy its content" in sent_prompt

ns["MODE"] = "sentence_only"; seen.clear()
ns["rewrite_paragraph"](job, {"calls": 0, "fallbacks": 0})
assert tau_s in seen[0] and "Example paragraph" not in seen[0] and len(seen) == len(job["sentences"])   # no paragraph template, no refine
ns["MODE"] = "direct"; seen.clear()
ns["rewrite_paragraph"](job, {"calls": 0, "fallbacks": 0})
assert len(seen) == 1 and "Example" not in seen[0] and job["text"] in seen[0]
pt = next(j for j in ns["ZS"]["jobs"] if not j["rewrite"])
assert ns["rewrite_paragraph"](pt, {"calls": 0, "fallbacks": 0}) == pt["text"]                       # short lines pass through
ns["MODE"] = "both"

# clean() and the length guard
assert ns["clean"]('Here is the rewritten sentence:\n"It works."') == "It works."
assert ns["usable"]("a b c d e f", "a b c d e f g h") and not ns["usable"]("", "a b") and not ns["usable"]("a " * 100, "a b c")

# Full cell with the tiny model (garbage answers are mostly rejected by the length guard, which is what we want here).
ns["ask"] = lambda prompt, n: "ok"
exec(cells["generate"], ns)
rows = [json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")]
assert len(rows) == 2 and all(r["variant"] == "zs2_both" and r["rewriter"] == "base" and not r["adapter_active"] for r in rows)
assert [r["id"] for r in rows] == ["blog:1000|seed260", "blog:1000|seed261"], [r["id"] for r in rows]
assert all(r["arm"] == "zs2_both" and r["stop_reason"] == "rewrite_complete" and r["llm_calls"] > 0 for r in rows)
# resume
before = ns["DRAFTS"].read_text(encoding="utf-8")
exec(cells["generate"], ns)
assert ns["DRAFTS"].read_text(encoding="utf-8") == before
lines = before.splitlines()
ns["DRAFTS"].write_text(lines[0] + "\n", encoding="utf-8")
exec(cells["generate"], ns)
assert len([json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")]) == 2
exec(cells["summary"], ns)
man = json.loads((ns["OUT"] / "manifest.json").read_text(encoding="utf-8"))
assert man["metrics"] is None and man["mode"] == "both" and "validation drafts only" in man["split_used"]
assert man["zerostylus_sha256"] == ns["ZS_SHA256"] and "sentence" in man["prompts"]

# The model path with the real (tiny) generate: make sure ask() itself runs and returns text.
txt = real_ask("Say hello.", 5)
assert isinstance(txt, str)

# Drafts must be train-template only: every template blog id is in included_train.
train_ids = {json.loads(l)["id"] for l in open(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl", encoding="utf-8")}
assert all(v["blog"] in train_ids for v in ns["ZS"]["sentence_templates"].values())
assert all(v["blog"] in train_ids for v in ns["ZS"]["paragraph_templates"].values())
print("\nSELFTEST 03 PASSED: hash guard, template prompts per mode, fallback, pass-through, resume, manifest, train-only templates")
shutil.rmtree(tmp, ignore_errors=True)
