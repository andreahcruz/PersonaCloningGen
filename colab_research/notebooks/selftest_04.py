"""Runs notebook 04's own code cells on the CPU with a tiny random Llama: file/prompt hash checks, the exact APR prompt reaches the
model, train-only articles, drafts file, resume, manifest. Usage: python -X utf8 selftest_04.py"""
import json, pathlib, shutil, tempfile

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
nb = json.loads((HERE / "04_apr_pilot.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest04_drive_"))
shutil.copytree(PKG / "UPLOAD_TO_DRIVE" / "data", tmp / "data")
shutil.copytree(PKG / "colab_research" / "local_bundles" / "checkpoint-250", tmp / "checkpoint-250")

ns = {"ROOT": tmp}
exec(cells["settings"], ns)
exec(cells["drive"], ns)
exec(cells["verify"], ns)
assert len(ns["APR"]["articles"]) == 30

bad = tmp / "data" / "apr_articles.json"
good = bad.read_text(encoding="utf-8")
bad.write_text(good.replace("Paraphrase the following", "Paraphrase the followinx", 1), encoding="utf-8")
try:
    exec(cells["verify"], dict(ns)); raise SystemExit("hash check failed to refuse a changed file")
except AssertionError as err:
    assert "hash mismatch" in str(err)
bad.write_text(good, encoding="utf-8")

import torch
from transformers import LlamaConfig, LlamaForCausalLM
exec(cells["tokenizer_helper"], ns)
tok = ns["load_tokenizer"](tmp / "checkpoint-250")
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=2, max_position_embeddings=8192, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
torch.manual_seed(0)
ns.update(model=LlamaForCausalLM(cfg).eval(), tokenizer=tok, torch=torch, RUN="selftest", OUT=tmp / "outputs" / "selftest", LIMIT_JOBS=2)
ns["OUT"].mkdir(parents=True)

# The generate cell with the real prompt; record what reaches the tokenizer's chat template.
seen = []
orig = tok.apply_chat_template
tok.apply_chat_template = lambda msgs, **kw: (seen.append(msgs[0]["content"]), orig(msgs, **kw))[1]
ns["MAX_NEW"] = 8
src_cell = cells["generate"].replace("min(2008, int(article[\"words\"] * 2.2) + 120)", "8")
assert src_cell != cells["generate"], "token-cap line changed; update the selftest"
exec(src_cell, ns)
rows = [json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")]
assert len(rows) == 2 and all(r["arm"] == "apr_paraphrases" and not r["adapter_active"] for r in rows)
first = ns["APR"]["articles"][0]
assert seen[0].startswith("Paraphrase the following article from a third-person perspective") and first["article"] in seen[0]
assert seen[0].endswith(first["article"] + "\n") or first["article"] in seen[0]
assert "Jason Lemkin pointed out" in seen[0] and "do not transfer that person's claim to Jason Lemkin" in seen[0]
# train-only
train_ids = {json.loads(l)["id"] for l in open(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl", encoding="utf-8")}
assert all(a["id"] in train_ids for a in ns["APR"]["articles"])
# resume
before = ns["DRAFTS"].read_text(encoding="utf-8")
exec(src_cell, ns)
assert ns["DRAFTS"].read_text(encoding="utf-8") == before
lines = before.splitlines(); ns["DRAFTS"].write_text(lines[0] + "\n", encoding="utf-8")
exec(src_cell, ns)
assert len([json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")]) == 2
exec(cells["summary"], ns)
man = json.loads((ns["OUT"] / "manifest.json").read_text(encoding="utf-8"))
assert man["adapter"] is None and "train-owned" in man["split_used"] and man["apr_sha256"] == ns["APR_SHA256"]
# a model with an adapter must be refused
ns["model"].peft_config = {"default": object()}
try:
    exec(src_cell, ns); raise SystemExit("adapter guard failed")
except AssertionError as err:
    assert "without the adapter" in str(err)
print("\nSELFTEST 04 PASSED: hash guards, exact APR prompt, train-only, resume, manifest, no-adapter guard")
shutil.rmtree(tmp, ignore_errors=True)
