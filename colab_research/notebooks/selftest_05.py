"""Runs notebook 05's own code cells on the CPU with a tiny random Llama: hash guards, prompt contents, identical-call dedupe,
cache resume, knockout bookkeeping (unparseable answer keeps the previous draft), snapshot files, trace and manifest.
Usage: python -X utf8 selftest_05.py
"""
import contextlib
import json
import pathlib
import shutil
import tempfile

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
nb = json.loads((HERE / "05_perfine.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest05_drive_"))
shutil.copytree(PKG / "UPLOAD_TO_DRIVE" / "data", tmp / "data")
shutil.copytree(PKG / "colab_research" / "local_bundles" / "checkpoint-250", tmp / "checkpoint-250")

ns = {"ROOT": tmp}
exec(cells["settings"], ns)
assert ns["VARIANT"] == "perfine_pg_q14" and ns["CRITIC_MODEL_ID"].startswith("unsloth/Qwen2.5-14B") and ns["T"] == 5 and ns["K_PROFILE"] == 4 and ns["CRITIC"]["rep"] == 1.0
ns["CRITIC_MODEL_ID"] = None                      # CPU test: no 14B model; routing to a second engine is tested below
ns["VARIANT"] = "perfine_pg"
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
ns["MAX_NEW_TOKENS"] = 16

import torch
from transformers import LlamaConfig, LlamaForCausalLM
exec(cells["tokenizer_helper"], ns)
tok = ns["load_tokenizer"](tmp / "checkpoint-250")
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=2, max_position_embeddings=16384, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
torch.manual_seed(0)
model = LlamaForCausalLM(cfg).eval()
switches = []
model.disable_adapter = lambda: (switches.append("off"), contextlib.nullcontext())[1]      # stands in for PEFT's context manager
ns.update(model=model, tokenizer=tok, torch=torch, RUN="selftest", OUT=tmp / "outputs" / "selftest",
          T=2, SNAPSHOTS=(1, 2), LIMIT_JOBS=2, BATCH=2)
ns["OUT"].mkdir(parents=True)
for cell in ("toolkit", "critic_model", "prompts", "helpers"):
    exec(cells[cell], ns)
assert ns["CRITIC_ENGINE"] == "main" and "critic" not in ns["ENGINES"]

# --- profile + prompts ---
row = ns["PANEL"][0]
prof = ns["profile_block"](row["id"])
assert prof.count("SAMPLE ") == 4 and "SAMPLE 4:" in prof
train_ids = {json.loads(l)["id"] for l in open(PKG / "teammate_score_pack/experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl", encoding="utf-8")}
assert all(it["id"] in train_ids for r in ns["RETR"].values() for it in r["retrieved"]), "a retrieved blog is not train-owned"
assert not (set(ns["RETR"]) & train_ids), "a panel article is in the train index"
assert len(prof.split()) <= 4 * 460 + 30, len(prof.split())
g = ns["GEN_TEMPLATE"].format(profile=prof, task=row["prompt"])
assert g.endswith(row["prompt"]) and "Blog post:" in g
c = ns["CRITIC_TEMPLATE"].format(task=row["prompt"], draft="DRAFT TEXT", profile=prof)
assert '"Tone Consistency"' in c and "DRAFT TEXT" in c and "Neighbor" not in c and "Rating" not in c and c.count("{") == c.count("}")
k = ns["KNOCKOUT_TEMPLATE"].format(profile=prof, task=row["prompt"], a="TEXT A", b="TEXT B")
assert "# Blog Post A:\nTEXT A" in k and "# Blog Post B:\nTEXT B" in k
# parsing
assert ns["knockout_answer"]('```json\n{"answer": "B", "explanation": "x"}\n```') == "B"
assert ns["knockout_answer"]("no idea") is None
fb, ok = ns["feedback_text"]('```json\n{"Tone Consistency": "a", "Vocabulary Match": "b", "Sentence Structure": "c", "Topic Relevance": "d"}\n```')
assert ok and "- Tone Consistency: a" in fb
assert ns["feedback_text"]("free text")[1] is False
assert ns["strip_format"]("Blog post: Hello") == "Hello"

# --- the loop with the tiny model (answers are garbage: knockout must keep the previous draft) ---
exec(cells["loop"], ns)
calls = ns["cost_summary"]()
# iteration 1: critic and refine calls of the two chains are identical -> run once (2 drafts: 2 gen + 2 critic + 2 refine) ...
assert calls["gen"]["calls"] == 2, calls
assert all(rec["knockout_answer"] is None and rec["kept"] == "previous" for j in range(2) for rec in ns["LOG"]["ko"][j])
assert switches, "the critic never switched the adapter off"
n_before = len(ns["CACHE"])
exec(cells["loop"], ns)                                           # resume: nothing new may be generated
assert len(ns["CACHE"]) == n_before, "resume re-ran finished calls"
exec(cells["summary"], ns)
out = ns["OUT"]
for name in ("profile_gen_T0", "perfine_plain_T1", "perfine_plain_T2", "perfine_ko_T1", "perfine_ko_T2"):
    rows = [json.loads(l) for l in open(out / name / "drafts.jsonl", encoding="utf-8")]
    assert len(rows) == 2 and rows[0]["id"] == "blog:1000|seed260" and rows[0]["arm"] == name, name
ko = [json.loads(l) for l in open(out / "perfine_ko_T2" / "drafts.jsonl", encoding="utf-8")]
y0 = [json.loads(l) for l in open(out / "profile_gen_T0" / "drafts.jsonl", encoding="utf-8")]
assert [r["text"] for r in ko] == [r["text"] for r in y0], "knockout with unparseable answers should keep the first draft"
trace = json.loads((out / "trace.json").read_text(encoding="utf-8"))
assert len(trace) == 2 and len(trace[0]["plain"]) == 2 and len(trace[0]["ko"]) == 2 and "feedback" in trace[0]["plain"][0]
man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
assert man["metrics"] is None and man["profile_in_generator"] is True and man["cost"]["critic"]["calls"] >= 1
assert "no reference answers" in man["split_used"] and len(man["deviations"]) >= 6

# --- profile only in the critic: the first draft is the control draft and no 'gen' call is made ---
ns2 = dict(ns)
ns2.update(PROFILE_IN_GENERATOR=False, OUT=tmp / "outputs" / "crit", T=1, SNAPSHOTS=(1,))
ns2["OUT"].mkdir(parents=True)
ns2["VARIANT"] = "perfine_crit"
for cell in ("toolkit", "critic_model", "prompts", "helpers"):
    exec(cells[cell], ns2)
exec(cells["loop"], ns2)
assert "gen" not in ns2["cost_summary"](), "no first-draft generation is expected when the control draft is reused"
assert ns2["Y0"][0]["text"] == ns2["CONTROL"]["blog:1000|seed260"]["text"]
assert ns2["gen_prompt"](ns2["PANEL"][0]) == ns2["PANEL"][0]["prompt"]
exec(cells["summary"], ns2)
assert (ns2["OUT"] / "control_T0" / "drafts.jsonl").is_file() and (ns2["OUT"] / "perfine_plain_T1" / "drafts.jsonl").is_file()
# --- validity guard: everything counts as "too short" -> one retry per refinement, then the previous draft is kept ---
ns3 = dict(ns)
ns3.update(PROFILE_IN_GENERATOR=False, OUT=tmp / "outputs" / "guard", T=1, SNAPSHOTS=(1,), GUARD_MIN_RATIO=1000.0)
ns3["OUT"].mkdir(parents=True)
for cell in ("toolkit", "critic_model", "prompts", "helpers"):
    exec(cells[cell], ns3)
exec(cells["loop"], ns3)
assert ns3["chains"]["plain"] == [y["text"] for y in ns3["Y0"]], "guard should keep the previous draft when both tries are too short"
assert all(rec["guard"] == "rejected twice: kept previous" for j in range(2) for rec in ns3["LOG"]["plain"][j])
assert ns3["cost_summary"]()["refine"]["calls"] == 4, ns3["cost_summary"]()      # 2 first tries + 2 retries
assert all(rec["knockout_raw"] is None for j in range(2) for rec in ns3["LOG"]["ko"][j]), "identical drafts must not be sent to the judge"
exec(cells["summary"], ns3)
assert json.loads((ns3["OUT"] / "manifest.json").read_text(encoding="utf-8"))["guard_events"] == 4
assert ns3["REFINE"]["rep"] == 1.0
# --- second engine: critic and knockout calls must go to the critic model, everything else to the generator ---
ns4 = dict(ns)
ns4.update(PROFILE_IN_GENERATOR=False, OUT=tmp / "outputs" / "engine", T=1, SNAPSHOTS=(1,), GUARD_MIN_RATIO=0.0)
ns4["OUT"].mkdir(parents=True)
for cell in ("toolkit", "critic_model", "prompts", "helpers"):
    exec(cells[cell], ns4)
torch.manual_seed(1)
model2 = LlamaForCausalLM(cfg).eval()
seen = {"main": 0, "critic": 0}
orig_main, orig_crit = ns4["ENGINES"]["main"][0].generate, model2.generate
ns4["ENGINES"]["main"][0].generate = lambda *a, **k: (seen.__setitem__("main", seen["main"] + 1), orig_main(*a, **k))[1]
model2.generate = lambda *a, **k: (seen.__setitem__("critic", seen["critic"] + 1), orig_crit(*a, **k))[1]
ns4["ENGINES"]["critic"] = (model2, tok)
ns4["CRITIC_ENGINE"] = "critic"
exec(cells["loop"], ns4)
kinds = {}
for r in ns4["CACHE"].values():
    kinds.setdefault(r["kind"], set()).add(r["engine"])
assert kinds["critic"] == {"critic"} and kinds["knockout"] == {"critic"} and kinds["refine"] == {"main"}, kinds
assert seen["critic"] > 0 and seen["main"] > 0
exec(cells["summary"], ns4)
mf = json.loads((ns4["OUT"] / "manifest.json").read_text(encoding="utf-8"))
assert "same weights" in mf["critic_and_knockout_judge"] or "Qwen" in mf["critic_and_knockout_judge"]
print("\nSELFTEST 05 PASSED: hash guards, prompts, train-only profile, dedupe, resume, knockout fallback, snapshots, trace, manifest, critic-only mode")
shutil.rmtree(tmp, ignore_errors=True)
