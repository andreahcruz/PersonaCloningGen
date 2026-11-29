"""Runs the notebook's own code cells on the CPU with a tiny random Llama, to test everything except the
4-bit GPU load and the real adapter: hash checks, validation-only panel, chat template, drafts file,
resume after a stop, and the manifest. Usage: python -X utf8 selftest.py
"""
import json
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
sys.path.insert(0, str(pathlib.Path(sys.argv[1])) if len(sys.argv) > 1 else "")

nb = json.loads((HERE / "01_generate_drafts.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest_drive_"))
shutil.copytree(PKG / "UPLOAD_TO_DRIVE" / "data", tmp / "data")
shutil.copytree(PKG / "colab_research" / "local_bundles" / "checkpoint-250", tmp / "checkpoint-250")

ns = {"ROOT": tmp}
exec(cells["settings"], ns)
exec(cells["drive"], ns)                      # no google.colab here, so it keeps ROOT
exec(cells["verify"], ns)
exec(cells["panel"], ns)
ns["MAX_NEW_TOKENS"] = 20            # keep the CPU test short; the real run uses the panel's 2008
assert ns["SEEDS"] == [260, 261] and len(ns["JOBS"]) == 24 and ns["PANEL"][0]["max_new_tokens"] == 2008
ns["JOBS"] = ns["JOBS"][:3]

# Stand in for the "load" cell: tiny random model, real tokenizer and chat template.
import torch
from transformers import LlamaConfig, LlamaForCausalLM

exec(cells["tokenizer_helper"], ns)
tok = ns["load_tokenizer"](tmp / "checkpoint-250")
assert tok.eos_token == "<|eot_id|>" and tok.convert_tokens_to_ids("<|eot_id|>") == 128009, (tok.eos_token,)
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096,
                  bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
torch.manual_seed(0)
ns["model"] = LlamaForCausalLM(cfg).eval()
ns["tokenizer"] = tok
ns["torch"] = torch
ns["RUN"] = "selftest"
ns["ARM"] = "base"                  # the tiny stand-in model has no adapter, so it is the "base" arm
ns["OUT"] = tmp / "outputs" / "selftest"
ns["OUT"].mkdir(parents=True)

exec(cells["generate"], ns)
drafts = ns["DRAFTS"]
rows = [json.loads(l) for l in open(drafts, encoding="utf-8")]
assert len(rows) == 3, rows
assert all(r["prompt"].startswith("Write a blog post in the style of Jason Lemkin about: ") for r in rows)
assert all(r["adapter_active"] is False for r in rows)
assert all(r["stop_reason"] in ("eos", "length_cap") and r["new_tokens"] <= 20 for r in rows)
assert [r["id"] for r in rows] == ["blog:1000|seed260", "blog:1000|seed261", "blog:1011|seed260"], [r["id"] for r in rows]
assert [r["seed"] for r in rows] == [260, 261, 260]

# Guard test: a model without an adapter must be refused when the arm says checkpoint250.
ns["ARM"] = "checkpoint250"
try:
    exec(cells["generate"], ns)
    raise SystemExit("GUARD FAILED: mismatched arm was accepted")
except AssertionError as err:
    assert "adapter=False" in str(err), err
ns["ARM"] = "base"

# Resume 1: nothing new should be written.
before = drafts.read_text(encoding="utf-8")
exec(cells["generate"], ns)
assert drafts.read_text(encoding="utf-8") == before, "resume wrote duplicates"

# Resume 2: drop the last draft (a stop mid-run) and re-run. Only that one is redone, with the same seed.
lines = before.splitlines()
drafts.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
exec(cells["generate"], ns)
redo = [json.loads(l) for l in open(drafts, encoding="utf-8")]
assert len(redo) == 3 and redo[-1]["id"] == rows[-1]["id"] and redo[-1]["seed"] == 260

exec(cells["summary"], ns)
man = json.loads((ns["OUT"] / "manifest.json").read_text(encoding="utf-8"))
assert man["metrics"] is None and "validation only" in man["split_used"]
assert all(p["split"] == "validation" for p in ns["PANEL"])

# The chat template should end with the assistant header so the model starts the answer.
rendered = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
assert rendered.rstrip().endswith("assistant<|end_header_id|>") or "assistant" in rendered[-60:], rendered[-80:]
print("\nSELFTEST PASSED. Panel:", [p["id"] for p in ns["PANEL"]][:4], "...")

# ---------------- length_hint variant ----------------
import io, contextlib
assert ns["make_prompt"]({"prompt": "Write a blog post in the style of Jason Lemkin about: Hi"}) == ns["PANEL"][0]["prompt"][:0] + "Write a blog post in the style of Jason Lemkin about: Hi", "control prompt must be untouched"
ns["VARIANT"] = "length_hint"
ns["LENGTH_WORDS"] = 600
hinted = ns["make_prompt"]({"prompt": "Write a blog post in the style of Jason Lemkin about: Hiring a VP?"})
assert hinted == "Write a blog post in the style of Jason Lemkin about: Hiring a VP? Write the post itself in about 600 words, with no title line.", hinted
hinted2 = ns["make_prompt"]({"prompt": "Write a blog post in the style of Jason Lemkin about: Dear SaaStr: Hi"})
assert hinted2.endswith("Hi. Write the post itself in about 600 words, with no title line."), hinted2

# The run name rule used by the load cell.
RUN_RULE = 'RUN_NAME or ((ARM if VARIANT == "control" else f"{ARM}_{VARIANT}") + (f"_c{CANDIDATE}" if CANDIDATE else ""))'
assert eval(RUN_RULE, {"RUN_NAME": None, "ARM": "checkpoint250", "VARIANT": "length_hint", "CANDIDATE": 0}) == "checkpoint250_length_hint"
assert eval(RUN_RULE, {"RUN_NAME": None, "ARM": "base", "VARIANT": "control", "CANDIDATE": 0}) == "base"
assert eval(RUN_RULE, {"RUN_NAME": None, "ARM": "checkpoint250", "VARIANT": "length_hint", "CANDIDATE": 1}) == "checkpoint250_length_hint_c1"
assert RUN_RULE in "".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"), "load cell lost the run rule"

# Plumbing: stop_strings are accepted by generate(), and a draft ending in a footer marker is labelled footer_stop.
ns["OUT"] = tmp / "outputs" / "selftest_length_hint"
ns["OUT"].mkdir(parents=True)
ns["JOBS"] = ns["JOBS"][:2]
real_generate = ns["model"].generate
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells["generate"], ns)
lh_rows = [json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")]
assert len(lh_rows) == 2 and all(r["variant"] == "length_hint" and r["length_words"] == 600 for r in lh_rows)
assert all("about 600 words, with no title line." in r["prompt"] for r in lh_rows)
assert all(r["stop_reason"] in ("eos", "length_cap", "footer_stop") for r in lh_rows)

import torch as _torch
marker_ids = _torch.tensor([tok.encode("\nMore here", add_special_tokens=False)])
class Wrapped:
    def __init__(self, inner): self.inner = inner
    def __getattr__(self, name): return getattr(self.inner, name)
    def generate(self, **kw):
        out = self.inner.generate(**kw)
        return _torch.cat([out, marker_ids.to(out.device)], dim=1)
ns["model"] = Wrapped(ns["model"])
ns["OUT"] = tmp / "outputs" / "selftest_footer"
ns["OUT"].mkdir(parents=True)
ns["JOBS"] = ns["JOBS"][:1]
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells["generate"], ns)
fr = [json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")][0]
assert fr["stop_reason"] == "footer_stop", fr["stop_reason"]
print("variant checks passed: prompt wording, run name, stop_strings accepted, footer_stop labelled")

# Best-of-N candidates: a new sampling seed, the panel seed kept as the item key, a separate id and run name.
ns["model"] = ns["model"].inner
ns["VARIANT"] = "control"; ns["CANDIDATE"] = 2
ns["OUT"] = tmp / "outputs" / "selftest_candidate"
ns["OUT"].mkdir(parents=True)
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells["generate"], ns)
cr = [json.loads(l) for l in open(ns["DRAFTS"], encoding="utf-8")][0]
assert cr["id"] == "blog:1000|seed260|c2" and cr["seed"] == 260 and cr["sample_seed"] == 2260 and cr["candidate"] == 2, cr
print("candidate checks passed: id suffix, sample seed, item seed kept, run names")

shutil.rmtree(tmp, ignore_errors=True)
