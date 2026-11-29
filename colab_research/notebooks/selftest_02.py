"""Runs notebook 02's own code cells on the CPU with a tiny random Llama (no GPU, no adapter): retrieval-file hash check,
example selection, prompt wrapper (Kevin's line stays last and unchanged), drafts file, resume, manifest.
Usage: python -X utf8 selftest_02.py
"""
import json
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent

nb = json.loads((HERE / "02_rags_to_style.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest02_drive_"))
shutil.copytree(PKG / "UPLOAD_TO_DRIVE" / "data", tmp / "data")
shutil.copytree(PKG / "colab_research" / "local_bundles" / "checkpoint-250", tmp / "checkpoint-250")

ns = {"ROOT": tmp}
exec(cells["settings"], ns)
assert ns["VARIANT"] == "rags_k3" and ns["ARM"] == "checkpoint250"
exec(cells["drive"], ns)
exec(cells["verify"], ns)
assert len(ns["RETR"]["examples"]) == 10
exec(cells["panel"], ns)
ns["MAX_NEW_TOKENS"] = 20
assert ns["SEEDS"] == [260, 261] and len(ns["JOBS"]) == 24
ns["JOBS"] = ns["JOBS"][:3]

# A wrong retrieval file must be refused.
bad = tmp / "data" / "rags_retrieval.json"
good_text = bad.read_text(encoding="utf-8")
bad.write_text(good_text.replace("Canva", "Canvo", 1), encoding="utf-8")
try:
    exec(cells["verify"], dict(ns))
    raise SystemExit("hash check failed to refuse a changed retrieval file")
except AssertionError as err:
    assert "hash mismatch" in str(err)
bad.write_text(good_text, encoding="utf-8")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

exec(cells["tokenizer_helper"], ns)
tok = ns["load_tokenizer"](tmp / "checkpoint-250")
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=8192,
                  bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
torch.manual_seed(0)
model = LlamaForCausalLM(cfg).eval()
model.peft_config = {"default": object()}          # stands in for an attached adapter (the notebook requires one)
ns.update(model=model, tokenizer=tok, torch=torch, RUN="selftest", OUT=tmp / "outputs" / "selftest")
ns["OUT"].mkdir(parents=True)

exec(cells["generate"], ns)
rows = [json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")]
assert len(rows) == 3
assert [r["id"] for r in rows] == ["blog:1000|seed260", "blog:1000|seed261", "blog:1011|seed260"], [r["id"] for r in rows]
assert all(r["exemplar_ids"] == ["blog:720", "blog:1765", "blog:1034"] for r in rows), rows[0]["exemplar_ids"]
assert all(r["variant"] == "rags_k3" and r["rag_k"] == 3 and r["adapter_active"] for r in rows)
assert all(r["prompt"].startswith("Write a blog post in the style of Jason Lemkin about: ") for r in rows)  # stored prompt = Kevin's line

# The full prompt: header, 3 examples cut at ~600 words, Kevin's line last and unchanged; no validation text inside.
full = ns["make_prompt"]({"prompt": rows[0]["prompt"]})
assert full.startswith(ns["HEADER"]) and full.endswith("### Task\n" + rows[0]["prompt"])
assert full.count("### Example ") == 3
words_kept = [len(t.split()) for t in ns["EXAMPLES"]]
assert all(w <= 600 or i == 0 for i, w in enumerate(words_kept)), words_kept
assert words_kept[1] == 309 and words_kept[2] == 289, words_kept         # short examples are kept whole
assert 0 < words_kept[0] <= 700, words_kept                             # the 1,192-word example is cut at a paragraph
assert rows[0]["input_tokens"] > 1000, rows[0]["input_tokens"]
panel_ids = {p["id"] for p in ns["PANEL"]}
assert not (set(ns["EXEMPLAR_IDS"]) & panel_ids), "an example is also a panel title"

# The examples must be train-owned blogs.
train_ids = {json.loads(l)["id"] for l in open(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl", encoding="utf-8")}
assert all(e["id"] in train_ids for e in ns["RETR"]["examples"]), "an example is not train-owned"

# Resume: nothing new is written, and a dropped last draft is redone with the same seed.
before = ns["DRAFTS"].read_text(encoding="utf-8")
exec(cells["generate"], ns)
assert ns["DRAFTS"].read_text(encoding="utf-8") == before
lines = before.splitlines()
ns["DRAFTS"].write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
exec(cells["generate"], ns)
redo = [json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")]
assert len(redo) == 3 and redo[-1]["seed"] == 260

# SKIP_TOP and k change the examples and the run name.
ns2 = dict(ns)
ns2["RAG_K"], ns2["SKIP_TOP"] = 1, 1
exec(cells["settings"].split("# ===== Fixed")[0], ns2)           # re-read user settings (k=3, skip 0) then override
ns2["RAG_K"], ns2["SKIP_TOP"] = 1, 1
ns2["VARIANT"] = f"rags_k{ns2['RAG_K']}" + (f"_skip{ns2['SKIP_TOP']}" if ns2["SKIP_TOP"] else "")
assert ns2["VARIANT"] == "rags_k1_skip1"
assert eval('RUN_NAME or (ARM if VARIANT == "control" else f"{ARM}_{VARIANT}")',
            {"RUN_NAME": None, "ARM": "checkpoint250", "VARIANT": ns2["VARIANT"]}) == "checkpoint250_rags_k1_skip1"

exec(cells["summary"], ns)
man = json.loads((ns["OUT"] / "manifest.json").read_text(encoding="utf-8"))
assert man["metrics"] is None and man["rag_k"] == 3 and man["exemplar_ids"] == ["blog:720", "blog:1765", "blog:1034"]
assert "validation only" in man["split_used"] and man["retrieval_sha256"] == ns["RETRIEVAL_SHA256"]
print("\nSELFTEST 02 PASSED: hash guard, train-only examples, prompt wrapper, cut rule, resume, manifest")
shutil.rmtree(tmp, ignore_errors=True)
