"""Runs notebook 06's own code cells on the CPU with a SCRIPTED model (no GPU, no download): hash guards, parsing, the serial
section flow, feedback applied one piece at a time, fallbacks on garbage, adapter on/off per call, cost accounting, resume, outputs.
Usage: python -X utf8 selftest_06.py
"""
import contextlib
import json
import pathlib
import re
import shutil
import tempfile
import time

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
nb = json.loads((HERE / "06_logic.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest06_drive_"))
shutil.copytree(PKG / "UPLOAD_TO_DRIVE" / "data", tmp / "data")
shutil.copytree(PKG / "colab_research" / "local_bundles" / "checkpoint-250", tmp / "checkpoint-250")

ns = {"ROOT": tmp}
exec(cells["settings"], ns)
assert ns["VARIANT"] == "logic" and ns["M_FEEDBACK"] == 3 and ns["K_RELATED"] == 3 and ns["PLAN_TEMP"] == 1.0
exec(cells["drive"], ns)
exec(cells["verify"], ns)
assert len(ns["RETR"]) == 12 and len(ns["CONTROL"]) == 24
for name in ("retrieval_panel.json", "control_trimmed.jsonl"):
    p = tmp / "data" / name
    good = p.read_text(encoding="utf-8")
    p.write_text(good.replace("Lemkin", "Lemkio", 1) if "Lemkin" in good else good[:-2] + "x\n", encoding="utf-8")
    try:
        exec(cells["verify"], dict(ns))
        raise SystemExit(f"hash check failed to refuse a changed {name}")
    except AssertionError as err:
        assert "hash mismatch" in str(err)
    p.write_text(good, encoding="utf-8")
exec(cells["panel"], ns)

import torch
from transformers import LlamaConfig, LlamaForCausalLM
exec(cells["tokenizer_helper"], ns)
tok = ns["load_tokenizer"](tmp / "checkpoint-250")
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=2, max_position_embeddings=16384, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
torch.manual_seed(0)
model = LlamaForCausalLM(cfg).eval()
ns.update(model=model, tokenizer=tok, torch=torch, RUN="selftest", OUT=tmp / "outputs" / "selftest", LIMIT_JOBS=2, BATCH=2, MAX_NEW_TOKENS=16)
ns["OUT"].mkdir(parents=True)
for cell in ("toolkit", "prompts", "helpers"):
    exec(cells[cell], ns)

# ---------------- parsing and rendering ----------------
P = ns
plans = P["parse_plan"]("Here is the plan:\n1. Why price matters: argues that pricing is the strongest lever.\n**Second point**: shows a worked example with numbers.\nReferences: a list of sources for the article\nThird: ok\nFourth section: tells the reader what to do on Monday.")
assert [t for t, _ in plans] == ["Why price matters", "Second point", "Fourth section"], plans    # preamble, 'References' and a too-short body are dropped
secs = P["parse_sections"]("```markdown\n## First\n- a one\n- a two\n### sub as point\n## Second\n* b one\n```")
assert [s["title"] for s in secs] == ["First", "Second"] and secs[0]["points"] == ["a one", "a two", "sub as point"] and secs[1]["points"] == ["b one"]
assert P["first_section"]("## Only title", 4) is None and P["first_section"]("## T\n- x\n- y\n- z", 2) == {"title": "T", "points": ["x", "y"]}
assert P["parse_sections"]("## References\n- x") == []
big = [{"title": f"Section {i}", "points": ["word " * 20] * 3} for i in range(7)]
assert len(P["render"](big).split()) <= 330, "render must shorten long outlines"
assert P["render"]([{"title": "A", "points": ["p1", "p2", "p3", "p4"]}]) == "1. A\n   - p1\n   - p2\n   - p3"
fb = P["parse_feedback"]('```json\n{"feedback 2": "second piece of advice here", "feedback 1": "first piece of advice here", "feedback 3": "third piece of advice here"}\n```')
assert fb == ["first piece of advice here", "second piece of advice here", "third piece of advice here"]
assert P["parse_feedback"]('not json "feedback 1": "an unquoted but long enough piece" tail') == ["an unquoted but long enough piece"]
assert P["parse_feedback"]("nothing") == []
rb = P["related_block"](next(iter(P["RETR"])))
assert rb.count("Related post:") == 3, rb[:300]
train_ids = {json.loads(l)["id"] for l in open(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl", encoding="utf-8")}
assert all(it["id"] in train_ids for r in P["RETR"].values() for it in r["retrieved"]), "related outlines must come from train-owned blogs"

# ---------------- scripted model: outputs depend only on the call kind and the prompt ----------------
seen = []          # (kind, adapter, prompt)


def fake_batch(batch):
    rows = []
    for t in batch:
        kind, prompt = t["kind"], t["prompt"]
        seen.append((kind, bool(t["adapter"]), prompt))
        if kind == "simple_outline":
            text = "## Simple A\n- a1\n- a2\n## Simple B\n- b1\n## Simple C\n- c1"
        elif kind == "plan":
            text = "Opening hook: states why this matters to founders now.\nThe hard truth: argues the common advice is wrong.\nWhat to do: gives three concrete steps for this quarter."
        elif kind == "draft_outline":
            title = prompt.split("The outline plan for this section:\n", 1)[1].split(":", 1)[0].strip()
            text = f"## {title}\n- draft point one for {title}\n- draft point two"
        elif kind == "premise":
            text = "a premise paragraph about the topic"
        elif kind.startswith("imitate"):
            title = prompt.split("The draft outline for this section of the blog post:\n## ", 1)[1].split("\n", 1)[0]
            text = f"## {title}\n- imitated point one\n- imitated point two\n- imitated point three"
        elif kind == "critic":
            text = '```json\n{"feedback 1": "make the first point concrete with a number", "feedback 2": "add the opposite view and rebut it", "feedback 3": "end with a next step for the week"}\n```'
        elif kind == "refine_outline":
            fbk = prompt.split("The feedback to refine the outline for this section:\n", 1)[1].split("\n", 1)[0]
            sect = prompt.split("The draft outline for this section of the blog post:\n", 1)[1]
            text = sect + f"\n- applied: {fbk[:22]}"
        elif kind.startswith("write_"):
            text = f"Written article for {kind}. " + "word " * 5
        else:
            raise AssertionError(kind)
        rows.append({"key": t["key"], "kind": kind, "adapter": bool(t["adapter"]), "engine": "main", "text": text, "new_tokens": len(text.split()),
                     "prompt_tokens": len(prompt.split()), "stop_reason": "eos", "seconds": 1.0, "batch_size": len(batch), "seed": t["seed"],
                     "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return rows


ns["_run_batch"] = fake_batch
exec(cells["loop"], ns)

kinds = {}
for k, adapter, _ in seen:
    kinds.setdefault(k, set()).add(adapter)
assert all(v == {False} for k, v in kinds.items() if not k.startswith("write_")), kinds       # planner, premise and critic: adapter OFF
assert all(v == {True} for k, v in kinds.items() if k.startswith("write_")), kinds           # writer: adapter ON
assert {"simple_outline", "plan", "draft_outline", "premise", "imitate_nofb", "imitate_logic", "critic", "refine_outline",
        "write_simple", "write_draft", "write_imitate", "write_logic"} <= set(kinds), set(kinds)

# serial flow: the second section's draft prompt contains the first section's finished outline
dprompts = [p for k, a, p in seen if k == "draft_outline"]
assert any("The previous sections' outlines:\n## Opening hook\n- draft point one for Opening hook" in p for p in dprompts), "previous section not passed on"
assert any("The previous sections' outlines:\n(none, this is the first section)" in p for p in dprompts)
# related outlines are in the imitation and critic prompts
assert all("Related post:" in p for k, a, p in seen if k in ("imitate_logic", "critic", "refine_outline"))
# feedback is applied one piece at a time: refine call k sees the outline produced by call k-1
rp = [p for k, a, p in seen if k == "refine_outline"]
assert any("make the first point concrete" in p for p in rp) and any("add the opposite view" in p for p in rp) and any("end with a next step" in p for p in rp)
assert any("- applied: make the first point c" in p and "add the opposite view" in p for p in rp), "second refinement must start from the first"
# the final logic outline has the imitated points plus three applied feedback points
sec = ns["LOGIC_OUT"][0][0]
assert sec["points"][:3] == ["imitated point one", "imitated point two", "imitated point three"] and len([p for p in sec["points"] if p.startswith("applied:")]) == 2, sec  # 5 points max
assert len(ns["LOGIC_OUT"][0]) == 3 and len(ns["IMIT"][0]) == 3 and len(ns["DRAFT"][0]) == 3
# the writer prompt = Kevin's one-line prompt + the compact outline
wp = [p for k, a, p in seen if k == "write_logic"][0]
assert wp.startswith("Write a blog post in the style of Jason Lemkin about: ") and "\n\nOutline to follow:\n1. Opening hook" in wp
assert not ns["FALLBACKS"], ns["FALLBACKS"]
n_before = len(ns["CACHE"])
exec(cells["loop"], ns)
assert len(ns["CACHE"]) == n_before, "resume re-ran finished calls"

exec(cells["summary"], ns)
out = ns["OUT"]
for name in ("control_T0", "logic_simple", "logic_draft", "logic_imitate", "logic_logic"):
    rows = [json.loads(l) for l in open(out / name / "drafts.jsonl", encoding="utf-8")]
    assert len(rows) == 2 and rows[0]["id"] == "blog:1000|seed260" and rows[0]["arm"] == name, name
man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
assert man["metrics"] is None and "no reference answers" in man["split_used"] and len(man["deviations"]) >= 8
cc = man["cost_by_condition"]
assert cc["logic"]["calls"] > cc["imitate"]["calls"] > cc["draft"]["calls"] > cc["simple"]["calls"], cc
assert man["fallbacks"] == 0 and json.loads((out / "outlines.json").read_text(encoding="utf-8"))["logic"]
assert json.loads((out / "trace.json").read_text(encoding="utf-8"))["chains"]["logic"]

# ---------------- garbage model: everything must fall back, nothing may crash ----------------
ns2 = dict(ns)
ns2.update(OUT=tmp / "outputs" / "garbage", CONDITIONS=["simple", "draft", "imitate", "logic"])
ns2["OUT"].mkdir(parents=True)
for cell in ("toolkit", "prompts", "helpers"):
    exec(cells[cell], ns2)


def garbage_batch(batch):
    rows = fake_batch(batch)
    for r in rows:
        if not r["kind"].startswith("write_"):
            r["text"] = "I cannot do that."
    return rows


ns2["_run_batch"] = garbage_batch
exec(cells["loop"], ns2)
assert len(ns2["FALLBACKS"]) >= 2 and all("fall" in f["what"] or "not parseable" in f["what"] for f in ns2["FALLBACKS"])
assert ns2["OUTLINES"]["logic"][0] == ns2["SIMPLE"][0], "an unparseable plan must fall back to the simple outline"
exec(cells["summary"], ns2)

# ---------------- partial garbage: one section fails to parse -> the draft section is kept ----------------
ns3 = dict(ns)
ns3.update(OUT=tmp / "outputs" / "partial", CONDITIONS=["imitate", "logic"])
ns3["OUT"].mkdir(parents=True)
for cell in ("toolkit", "prompts", "helpers"):
    exec(cells[cell], ns3)


def partial_batch(batch):
    rows = fake_batch(batch)
    for r in rows:
        if r["kind"] == "refine_outline":
            r["text"] = "no outline here"
        if r["kind"] == "critic":
            r["text"] = "not json"
    return rows


ns3["_run_batch"] = partial_batch
exec(cells["loop"], ns3)
assert ns3["LOGIC_OUT"][0] == ns3["IMIT"][0], "without usable feedback the logic chain equals the imitate chain"
assert any("critic feedback" in f["what"] for f in ns3["FALLBACKS"])
print("\nSELFTEST 06 PASSED: hash guards, parsing, serial section flow, one-feedback-at-a-time refinement, adapter off for planning and on for writing, cost ladder, resume, fallbacks")
shutil.rmtree(tmp, ignore_errors=True)
