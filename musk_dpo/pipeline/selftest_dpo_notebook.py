"""Runs notebook 07's code cells on the CPU with a SCRIPTED model (no GPU, no download): input hash and train-only guards,
output cleaning, the generation and judge stages, resume without repeating calls, and the saved files.

    python -X utf8 selftest_dpo_notebook.py
"""
import contextlib
import io
import json
import pathlib
import shutil
import tempfile

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
nb = json.loads((ROOT / "notebooks" / "07_musk_dpo_pilot.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest07_"))
(tmp / "musk_dpo").mkdir()
shutil.copy2(ROOT / "data" / "pilot_input.jsonl", tmp / "musk_dpo" / "pilot_input.jsonl")
shutil.copy2(ROOT / "data" / "train_full_input.jsonl", tmp / "musk_dpo" / "train_full_input.jsonl")
# a finished pilot run on "Drive": its cache must be carried into the full run
(tmp / "outputs" / "musk_dpo_pilot").mkdir(parents=True)
seed_line = '{"key": "pilot-call", "kind": "brief", "text": "x", "new_tokens": 1, "prompt_tokens": 1, "seconds": 0.1}\n'
(tmp / "outputs" / "musk_dpo_pilot" / "calls.jsonl").write_text(seed_line, encoding="utf-8")

ns = {"ROOT": tmp}
exec(cells["settings"], ns)
assert ns["INPUT_FILE"] == "train_full_input.jsonl" and ns["RUN_NAME"] == "musk_dpo_full" and ns["INPUT_SHA256"]
ns["LIMIT"] = 5
exec(cells["drive"], ns)
assert (ns["OUT"] / "calls.jsonl").read_text(encoding="utf-8") == seed_line, "pilot cache was not carried into the full run"
exec(cells["inputs"], ns)
assert len(ns["TWEETS"]) == 5

# guard: a changed input file is refused
p = tmp / "musk_dpo" / "train_full_input.jsonl"
good = p.read_bytes()
p.write_bytes(good.replace(b'"train"', b'"train" ', 1))
try:
    exec(cells["inputs"], dict(ns))
    raise SystemExit("input hash check did not refuse a changed file")
except AssertionError as e:
    assert "hash mismatch" in str(e)
p.write_bytes(good)
# guard: a non-train tweet is refused (hash check off)
p.write_bytes(good.replace(b'"split": "train"', b'"split": "test"', 1))
try:
    exec(cells["inputs"], {**ns, "INPUT_SHA256": None})
    raise SystemExit("train-only check did not refuse a test tweet")
except AssertionError as e:
    assert "train-split" in str(e)
p.write_bytes(good)

import torch
from transformers import PreTrainedTokenizerFast
tok_dir = ROOT.parent / "colab_research" / "colab_research" / "local_bundles" / "checkpoint-250"
tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_dir / "tokenizer.json"), eos_token="<|eot_id|>")
tok.chat_template = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")


class Dummy:                     # never called: the scripted batch function replaces generation
    device = "cpu"


ns.update(model=Dummy(), tokenizer=tok, torch=torch)
for c in ("toolkit", "prompts", "helpers"):
    exec(cells[c], ns)

# cleaning
cb = ns["clean_brief"]
assert cb('Instruction: Write a post saying X.\n\nFactual claims:\n- X') == ("Write a post saying X.", False)
assert cb("UNCLEAR") == ("", True) and cb("unclear, it replies to someone")[1] is True
assert ns["clean_title"]('Title: "Rockets Are Hard"\nextra') == "Rockets Are Hard"
assert ns["clean_post"]('Rewrite: "The test went well."') == "The test went well."
assert ns["clean_post"]("The test went well.\n\nNote: I kept the numbers.") == "The test went well."

CALLS = []


def fake_batch(batch):
    rows = []
    for t in batch:
        CALLS.append(t["kind"])
        k = t["kind"]
        h = abs(hash(t["prompt"] + str(t["seed"]))) % 10000                   # outputs differ per prompt, so no two tasks collapse
        if k == "brief":
            text = f"Instruction: Write a post announcing thing {h}.\n\nTopic: thing"
        elif k == "title":
            text = f'"A Plain Title {h}"'
        elif k == "para":
            text = f"Rewrite: A plain version number {t['seed']}."
        elif k in ("base_brief", "base_title"):
            text = f"A base model post {h}."
        elif k == "judge_pair":
            text = '```json\n{"same_meaning": true, "b_adds_facts": false, "b_drops_facts": false, "same_stance": true, "stance_strength": "same", "same_sentiment": true, "b_is_fluent_and_coherent": true, "b_is_plainer_than_a": True, "problem": ""}\n```'
        elif k == "judge_brief":
            text = '{"covers_main_content": true, "adds_information_not_in_post": false, "keeps_stance_and_strength": true, "standalone_for_a_writer": true, "problem": ""}'
        else:
            raise AssertionError(k)
        rows.append({"key": t["key"], "kind": k, "adapter": False, "engine": t.get("engine", "main"), "text": text,
                     "new_tokens": 5, "prompt_tokens": len(t["prompt"]) // 4, "stop_reason": "eos", "seconds": 0.1,
                     "batch_size": len(batch), "seed": t["seed"], "created_utc": "x"})
    return rows


ns["_run_batch"] = fake_batch
ns["judge_model"], ns["judge_tok"] = Dummy(), tok
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells["generate"], ns)
    exec(cells["judge"], ns)
    exec(cells["save"], ns)
n_first = len(CALLS)
assert n_first == 5 * (2 + 1 + 3 + 2 + 1) + 5 * 6 + 5 * 2, n_first      # 9 generation calls, 6 pair checks, 2 brief checks per tweet
gens = [json.loads(l) for l in open(ns["OUT"] / "generations.jsonl", encoding="utf-8")]
g = gens[0]
b1 = g["briefs"][0]
assert len(g["briefs"]) == 2 and g["briefs"][0]["brief"] != g["briefs"][1]["brief"]
assert b1["brief"].startswith("Write a post announcing thing ") and "Topic" not in b1["brief"] and not b1["unclear"]
assert b1["prompt"].endswith(f"Make it a single social media post of about {g['n_words']} words.") and b1["base"].startswith("A base model post")
assert g["prompt_title"].startswith("Write a social media post about: A Plain Title ") and "\"" not in g["prompt_title"]
assert g["paraphrases"] == ["A plain version number 1.", "A plain version number 2.", "A plain version number 3."]
assert set(g["judge"]) == {"para_1", "para_2", "para_3", "base_brief_1", "base_brief_2", "base_title", "brief_1", "brief_2"}
assert g["judge"]["para_1"]["parsed"]["b_is_plainer_than_a"] is True          # Python-style True is repaired
man = json.loads((ns["OUT"] / "manifest.json").read_text(encoding="utf-8"))
assert man["generator"]["adapter"] is None and man["n_tweets"] == 5 and man["n_briefs"] == 2 and "brief" in man["cost_by_kind"]

# resume: a fresh session (cache reloaded from Drive) must not call the model again
ns2 = {"ROOT": tmp}
for c in ("settings",):
    exec(cells[c], ns2)
ns2["LIMIT"] = 5
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells["drive"], ns2)
    exec(cells["inputs"], ns2)
    ns2.update(model=Dummy(), tokenizer=tok, torch=torch)
    for c in ("toolkit", "prompts", "helpers"):
        exec(cells[c], ns2)
    ns2["_run_batch"] = fake_batch
    ns2["judge_model"], ns2["judge_tok"] = Dummy(), tok
    exec(cells["generate"], ns2)
    exec(cells["judge"], ns2)
assert len(CALLS) == n_first, f"resume repeated {len(CALLS) - n_first} calls"

# briefs_only mode: held-out tweets only, briefs and brief checks only, train tweets refused
shutil.copy2(ROOT / "data" / "eval_input.jsonl", tmp / "musk_dpo" / "eval_input.jsonl")
ns3 = {"ROOT": tmp}
exec(cells["settings"].replace('MODE = "dpo_pairs"', 'MODE = "briefs_only"', 1), ns3)
assert ns3["INPUT_FILE"] == "eval_input.jsonl" and ns3["RUN_NAME"] == "musk_eval_briefs" and ns3["INPUT_SHA256"]
ns3["LIMIT"] = 4
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells["drive"], ns3)
    exec(cells["inputs"], ns3)
    assert {t["split"] for t in ns3["TWEETS"]} <= {"val", "test", "chrono_test"}
    ns3.update(model=Dummy(), tokenizer=tok, torch=torch)
    for c in ("toolkit", "prompts", "helpers"):
        exec(cells[c], ns3)
    ns3["_run_batch"] = fake_batch
    ns3["judge_model"], ns3["judge_tok"] = Dummy(), tok
    before = len(CALLS)
    exec(cells["generate"], ns3)
    exec(cells["judge"], ns3)
    exec(cells["save"], ns3)
new = CALLS[before:]
assert sorted(set(new)) == ["brief", "judge_brief"] and len(new) == 4 * 2 * 2, new
eg = [json.loads(l) for l in open(ns3["OUT"] / "generations.jsonl", encoding="utf-8")]
assert all(g["paraphrases"] == [] and not g.get("base_title") and len(g["briefs"]) == 2 for g in eg)
assert json.loads((ns3["OUT"] / "manifest.json").read_text(encoding="utf-8"))["mode"] == "briefs_only"
p2 = tmp / "musk_dpo" / "eval_input.jsonl"
bad = p2.read_text(encoding="utf-8").replace('"split": "test"', '"split": "train"', 1)
p2.write_text(bad, encoding="utf-8")
try:
    exec(cells["inputs"], {**ns3, "INPUT_SHA256": None, "LIMIT": None})
    raise SystemExit("briefs_only accepted a train tweet")
except AssertionError as e:
    assert "must only use" in str(e)
print("briefs_only checks passed: held-out splits only, briefs + brief checks only, train tweets refused")

shutil.rmtree(tmp, ignore_errors=True)
print(f"SELFTEST PASSED: guards, cleaning, {n_first} scripted calls, judge parsing, outputs, resume without repeats")
