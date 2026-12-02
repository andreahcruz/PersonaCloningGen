"""Builds notebooks/07_musk_dpo_pilot.ipynb: generate DPO candidates for the Musk pilot on Colab (tasks 2, 3, 4-LLM, 6).

For every pilot tweet (train split only) the base model writes:
  brief            neutral content brief (the DPO prompt)                          task 2
  title            a synthetic title (comparison prompt, like Lemkin's titles)     task 6
  para_1..N        N neutral paraphrases (rejected candidates)                     task 3
  base_brief       the base model's own post written from the brief only           task 6 (generated negative)
  base_title       the base model's own post written from the title only           task 6
Then a different model family (Qwen 2.5 7B) checks each brief and each (tweet, candidate) pair (task 4, LLM part).
Deterministic, NLI, sentiment and style checks, the choice of the best candidate and the DPO files are made on the laptop
(or in Colab) by qa_and_build.py, from the generations.jsonl this notebook writes.

    python -X utf8 build_notebook_dpo.py
"""
import hashlib
import json
import pathlib

from llm_toolkit_cell import TOOLKIT

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
PILOT = ROOT / "data" / "pilot_input.jsonl"
PILOT_SHA = hashlib.sha256(PILOT.read_bytes()).hexdigest()
EVAL_SHA = hashlib.sha256((ROOT / "data" / "eval_input.jsonl").read_bytes()).hexdigest()
FULL_SHA = hashlib.sha256((ROOT / "data" / "train_full_input.jsonl").read_bytes()).hexdigest()
PROMPTS_SRC = (HERE / "prompts.py").read_text(encoding="utf-8")
PROMPTS_SHA = hashlib.sha256(PROMPTS_SRC.encode("utf-8")).hexdigest()

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text, name):
    CELLS.append({"cell_type": "code", "metadata": {"name": name}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Musk DPO pilot: neutral briefs and neutral rewrites

For each pilot tweet (train split only), the **unadapted base model** (Llama 3.1 8B Instruct, the model the DPO run
will start from) writes a neutral content brief, a synthetic title, a few neutral rewrites of the tweet, and its own
posts from the brief and from the title. Then **Qwen 2.5 7B** (a different model family, so it does not grade its own
writing) checks every brief and every tweet/rewrite pair.

Nothing is trained here. The output is `outputs/musk_dpo_pilot/generations.jsonl`. The laptop script
`qa_and_build.py` then runs the other checks, picks the best rewrite per tweet and writes the DPO files.

**Before running:** put `pilot_input.jsonl` in `My Drive/colab research/musk_dpo/`. Run all cells. If the session
drops, run all again: finished model calls are cached on Drive and are not repeated.
""")

code(f'''
# ===== Settings you may change =====
DRIVE_FOLDER = "colab research"
MODE = "dpo_pairs"                   # "dpo_pairs" = DPO data from TRAIN tweets | "briefs_only" = evaluation briefs from HELD-OUT tweets
DPO_INPUT = "train_full_input.jsonl" # dpo_pairs input: "train_full_input.jsonl" (all 1,526 clean train tweets) or "pilot_input.jsonl" (the 300 pilot tweets)
INPUT_FILE = DPO_INPUT if MODE == "dpo_pairs" else "eval_input.jsonl"     # in My Drive/colab research/musk_dpo/
RUN_NAME = {{"pilot_input.jsonl": "musk_dpo_pilot", "train_full_input.jsonl": "musk_dpo_full"}}[DPO_INPUT] if MODE == "dpo_pairs" else "musk_eval_briefs"
SEED_CACHE_FROM = "musk_dpo_pilot"   # the full run starts from the pilot's finished model calls (same prompts, not repeated)
N_PARAPHRASES = 3                    # neutral rewrite candidates per tweet (the best one is picked later)
N_BRIEFS = 2                         # brief candidates per tweet (the best one that passes the checks is kept)
BATCH = 16                           # lower it if you see "out of memory" (the code also halves it on its own)
LIMIT = None                         # e.g. 10 for a quick trial; None = every tweet in the input file
RUN_JUDGE = True                     # the Qwen checks; False = generation only

# ===== Fixed =====
GEN_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"          # the unadapted base model
GEN_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
JUDGE_MODEL_ID = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
JUDGE_REVISION = "bdd404162d94997f390efbfa660eb3f21cbbc81d"
INPUT_SHA256 = {{"pilot_input.jsonl": "{PILOT_SHA}", "eval_input.jsonl": "{EVAL_SHA}",
                "train_full_input.jsonl": "{FULL_SHA}"}}.get(INPUT_FILE)   # as built on the laptop
PROMPTS_SHA256 = "{PROMPTS_SHA}"
DECODING = {{
    "brief": dict(max_new=140, temp=0.3, top_p=0.9, rep=1.0),
    "title": dict(max_new=24, temp=0.3, top_p=0.9, rep=1.0),
    "para": dict(max_new=200, temp=0.8, top_p=0.95, rep=1.0),
    "base": dict(max_new=200, temp=0.7, top_p=0.9, rep=1.0),
    "judge": dict(max_new=160, temp=0.1, top_p=1.0, rep=1.0),
}}
''', "settings")

code('''
# Mount Google Drive and find the folder.
from pathlib import Path
try:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive") / DRIVE_FOLDER
except ImportError:                      # running somewhere else (the local self-test sets ROOT itself)
    ROOT = Path(globals().get("ROOT", "."))
assert ROOT.is_dir(), f"Drive folder not found: {ROOT}"
DATA = ROOT / "musk_dpo"
OUT = ROOT / "outputs" / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)
# The full run reuses the pilot's finished model calls: same prompts and settings give the same cache keys.
_seed = ROOT / "outputs" / SEED_CACHE_FROM / "calls.jsonl"
if RUN_NAME == "musk_dpo_full" and not (OUT / "calls.jsonl").exists() and _seed.exists():
    import shutil
    shutil.copy2(_seed, OUT / "calls.jsonl")
    print("started the cache from", _seed)
print("input folder:", DATA, "| output folder:", OUT)
''', "drive")

code('''
# Check the GPU and install the libraries (Colab's own torch stays as it is).
import subprocess, sys
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout or "NO GPU: change the runtime type to GPU")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.46,<5", "bitsandbytes>=0.45",
                "accelerate>=1.0", "safetensors", "sentencepiece", "huggingface_hub"], check=False)
''', "install")

code('''
# Read the pilot tweets and check the file is the one built on the laptop.
import hashlib, json
raw = (DATA / INPUT_FILE).read_bytes()
if INPUT_SHA256:
    got = hashlib.sha256(raw).hexdigest()
    assert got == INPUT_SHA256, f"input hash mismatch ({got[:16]}...): re-upload {INPUT_FILE} from the laptop"
TWEETS = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
assert MODE in ("dpo_pairs", "briefs_only"), MODE
ALLOWED = {"train"} if MODE == "dpo_pairs" else {"val", "test", "chrono_test"}
assert all(t["split"] in ALLOWED for t in TWEETS), f"{MODE} must only use {sorted(ALLOWED)} tweets (DPO data from train-split tweets only)"
if LIMIT:
    TWEETS = TWEETS[:LIMIT]
print(len(TWEETS), "tweets | example:", TWEETS[0]["text"][:120])
''', "inputs")

code('''
# Load the base model (4-bit). No adapter: these negatives must come from the unadapted model.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
if "model" not in globals():
    assert torch.cuda.is_available(), "No GPU. Runtime > Change runtime type > GPU, then run again."
    _compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    _q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=_compute)
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_ID, revision=GEN_REVISION)
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL_ID, revision=GEN_REVISION, quantization_config=_q, device_map="auto").eval()
    print("loaded", GEN_MODEL_ID, "| GPU:", torch.cuda.get_device_name(0))
assert not hasattr(model, "peft_config"), "the generator must be the base model without an adapter"
''', "load_generator")

code(TOOLKIT, "toolkit")

code(PROMPTS_SRC.replace('"""Prompt templates', '# Prompts (same file as scripts/prompts.py on the laptop)\n"""Prompt templates', 1), "prompts")

code(r'''
# Cleaning helpers: keep only what the prompt asked for.
import re


def clean_brief(text):
    t = text.strip()
    t = re.sub(r"^(instruction|brief)\s*:\s*", "", t, flags=re.I).strip()
    if t.upper().startswith("UNCLEAR"):
        return "", True
    t = re.split(r"\n\s*\n", t)[0].strip()                 # the first paragraph only (small models add lists after it)
    t = t.split("\n")[0].strip() if t.lower().startswith("write") else t
    t = t.strip('"“” ')
    return t, False


def clean_title(text):
    t = text.strip().split("\n")[0]
    t = re.sub(r"^title\s*:\s*", "", t, flags=re.I)
    return t.strip('"“”*# ').strip()


def clean_post(text):
    t = text.strip()
    t = re.sub(r"^(rewrite|post|here is[^:\n]*)\s*:\s*", "", t, flags=re.I).strip()
    t = re.split(r"\n\s*\n(?=(note|this rewrite|i (have|kept)|explanation)\b)", t, flags=re.I)[0].strip()
    if len(t) > 1 and t[0] in '"“' and t[-1] in '"”':
        t = t[1:-1].strip()
    return t


def fmt_line(t):
    return BRIEF_FORMAT.format(n_words=t["n_words"])
''', "helpers")

code(r'''
# Stage 1: generation with the base model. Every call is cached on Drive, so this cell resumes after a disconnect.
import time
t_start = time.time()


def task(kind, prompt, dec, seed=1):
    d = DECODING[dec]
    return {"kind": kind, "prompt": prompt, "adapter": False, "max_new": d["max_new"], "temp": d["temp"],
            "top_p": d["top_p"], "rep": d["rep"], "seed": seed}


briefs = run_tasks([task("brief", BRIEF.format(tweet=t["text"]), "brief", seed=s) for t in TWEETS for s in range(1, N_BRIEFS + 1)])
FULL = MODE == "dpo_pairs"            # briefs_only: no titles, rewrites or base posts (held-out tweets only get a brief)
titles = run_tasks([task("title", TITLE.format(tweet=t["text"]), "title") for t in TWEETS]) if FULL else [{"text": ""}] * len(TWEETS)
paras = run_tasks([task("para", PARAPHRASE.format(tweet=t["text"], n_words=t["n_words"], max_words=round(t["n_words"] * 1.15) + 1), "para", seed=s)
                   for t in TWEETS for s in range(1, N_PARAPHRASES + 1)]) if FULL else []

GEN = {}
for i, t in enumerate(TWEETS):
    ti = clean_title(titles[i]["text"])
    bl = []
    for k in range(N_BRIEFS):
        raw_b = briefs[i * N_BRIEFS + k]["text"]
        b, unclear = clean_brief(raw_b)
        bl.append({"k": k + 1, "raw": raw_b, "brief": b, "unclear": unclear, "prompt": (b + fmt_line(t)) if b else ""})
    GEN[t["id"]] = {
        **t,
        "briefs": bl,
        "title_raw": titles[i]["text"], "title": ti,
        "prompt_title": (TITLE_PROMPT.format(title=ti) + "." + fmt_line(t)) if ti else "",
        "paraphrases": [clean_post(paras[i * N_PARAPHRASES + k]["text"]) for k in range(N_PARAPHRASES)] if FULL else [],
        "para_raw": [paras[i * N_PARAPHRASES + k]["text"] for k in range(N_PARAPHRASES)] if FULL else [],
    }

need_bb = [(g, b) for g in GEN.values() for b in g["briefs"] if b["prompt"]] if FULL else []
need_bt = [g for g in GEN.values() if g["prompt_title"]] if FULL else []
bb = run_tasks([task("base_brief", BASE_FROM_PROMPT.format(prompt=b["prompt"]), "base") for _, b in need_bb])
bt = run_tasks([task("base_title", BASE_FROM_PROMPT.format(prompt=g["prompt_title"]), "base") for g in need_bt])
for (g, b), r in zip(need_bb, bb):
    b["base"] = clean_post(r["text"])
for g, r in zip(need_bt, bt):
    g["base_title"] = clean_post(r["text"])
n_unclear = sum(all(b["unclear"] for b in g["briefs"]) for g in GEN.values())
print(f"generation done in {time.time() - t_start:.0f} s | tweets where every brief said UNCLEAR: {n_unclear}")
''', "generate")

code(r'''
# Stage 2: Qwen checks every brief and every (tweet, candidate) pair. Different model family from the generator.
import gc, json, re
JUDGED = {}


def parse_json(text):
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        try:
            return json.loads(re.sub(r"\b(True|False)\b", lambda x: x.group(1).lower(), m.group(0)))
        except Exception:
            return None


if RUN_JUDGE:
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20e9 and "model" in globals():
        del model                                   # a 16 GB GPU cannot hold both 4-bit models
        ENGINES.pop("main", None)
        gc.collect(); torch.cuda.empty_cache()
        print("generator unloaded to make room for the judge")
    if "judge_model" not in globals():
        _compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        _q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=_compute)
        judge_tok = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID, revision=JUDGE_REVISION)
        judge_model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, revision=JUDGE_REVISION, quantization_config=_q, device_map="auto").eval()
    prepare_tokenizer(judge_tok)
    ENGINES["judge"] = (judge_model, judge_tok)

    def jtask(kind, prompt):
        d = DECODING["judge"]
        return {"kind": kind, "prompt": prompt, "adapter": False, "engine": "judge", "max_new": d["max_new"],
                "temp": d["temp"], "top_p": d["top_p"], "rep": d["rep"], "seed": 7}

    pairs = []                                       # (tweet id, candidate name, candidate text)
    for g in GEN.values():
        for k, p in enumerate(g["paraphrases"]):
            if p:
                pairs.append((g["id"], f"para_{k + 1}", p))
        for b in g["briefs"]:
            if b.get("base"):
                pairs.append((g["id"], f"base_brief_{b['k']}", b["base"]))
        if g.get("base_title"):
            pairs.append((g["id"], "base_title", g["base_title"]))
    pj = run_tasks([jtask("judge_pair", PAIR_JUDGE.format(a=GEN[i]["text"], b=c)) for i, _, c in pairs])
    with_brief = [(g, b) for g in GEN.values() for b in g["briefs"] if b["brief"]]
    bj = run_tasks([jtask("judge_brief", BRIEF_JUDGE.format(tweet=g["text"], brief=b["brief"])) for g, b in with_brief])
    for (i, name, _), r in zip(pairs, pj):
        GEN[i].setdefault("judge", {})[name] = {"raw": r["text"], "parsed": parse_json(r["text"])}
    for (g, b), r in zip(with_brief, bj):
        g.setdefault("judge", {})[f"brief_{b['k']}"] = {"raw": r["text"], "parsed": parse_json(r["text"])}
    bad = sum(v["parsed"] is None for g in GEN.values() for v in g.get("judge", {}).values())
    print(f"judge done | {len(pj)} pair checks, {len(bj)} brief checks, {bad} answers could not be parsed")
''', "judge")

code(r'''
# Save everything (raw model text included) and a manifest with models, prompts and cost.
import platform
with open(OUT / "generations.jsonl", "w", encoding="utf-8") as h:
    for g in GEN.values():
        h.write(json.dumps(g, ensure_ascii=False) + "\n")
manifest = {
    "run": RUN_NAME, "mode": MODE, "input_file": INPUT_FILE, "input_sha256": INPUT_SHA256, "prompts_sha256": PROMPTS_SHA256,
    "n_tweets": len(GEN), "n_paraphrases": N_PARAPHRASES, "n_briefs": N_BRIEFS,
    "generator": {"model": GEN_MODEL_ID, "revision": GEN_REVISION, "adapter": None},
    "judge": {"model": JUDGE_MODEL_ID, "revision": JUDGE_REVISION} if RUN_JUDGE else None,
    "decoding": DECODING, "batch_size": BATCH,
    "cost_by_kind": cost_summary(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "python": platform.python_version(),
    "split_used": "train only (checked)" if MODE == "dpo_pairs" else "val, test, chrono_test: briefs only, for evaluation prompts (checked)",
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print("saved", OUT / "generations.jsonl")
print(json.dumps(manifest["cost_by_kind"], indent=1))
''', "save")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "07_musk_dpo_pilot.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, "with", sum(c["cell_type"] == "code" for c in CELLS), "code cells")
