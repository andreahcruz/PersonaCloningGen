"""Builds 01_generate_drafts.ipynb: write blog drafts for Kevin's 12-title development panel on Colab.

One notebook, two arms:
  ARM = "checkpoint250"  Llama 3.1 8B + Kevin's checkpoint-250 adapter (the control to beat)
  ARM = "base"           the same Llama 3.1 8B with no adapter (a second reference)

Rules it follows from Kevin's handoff: validation titles only, never the 32-topic test, the panel's own one-line
prompt, retrieval off, temperature 0.7, top-p 0.9, repetition penalty 1.15, token cap and seeds taken from the panel
file, no token in the notebook. The generation cells are plain Python so selftest.py can run them on a tiny model
without a GPU.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).parent

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text, name=None):
    cell = {"cell_type": "code", "metadata": {"name": name} if name else {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n").splitlines(True)}
    CELLS.append(cell)


md("""
# Draft writer: checkpoint-250 control (and base model)

Writes blog drafts for **Kevin's 12-title development panel** (`FROZEN_DIAGNOSTIC_PANEL.jsonl`, seeds 260 and 261, so 24
drafts per arm) with his exact prompt and decoding settings. Each draft is saved to Google Drive as soon as it is
written, so a disconnect does not lose work. It does **not** score anything and it never touches the 32-topic test.

**How to run:** Runtime > Change runtime type > GPU (A100 or T4), then Runtime > Run all. Run it twice: once with
`ARM = "checkpoint250"` and once with `ARM = "base"`.

Drive layout expected inside `My Drive/colab research`: the 7 adapter files (directly in the folder or in a
`checkpoint-250` subfolder) and a `data` folder containing `FROZEN_DIAGNOSTIC_PANEL.jsonl`.
""")

code('''
# ===== Settings you may change =====
ARM = "checkpoint250"     # "checkpoint250" = base + adapter (the control) | "base" = no adapter
DRIVE_FOLDER = "colab research"
VARIANT = "control"       # "control" = Kevin's exact one-line prompt | "length_hint" = same prompt + length hint + footer stop strings
LENGTH_WORDS = 600        # only used by "length_hint". Real train blogs have a median of 689 words; checkpoint-250 wrote 528.
RUN_NAME = None           # leave None to name the run after the arm (and variant)
CANDIDATE = 0             # 0 = the original panel sample. 1, 2, ... = an extra sample of every draft for best-of-N
                          # (sampling seed = panel seed + 1000 * CANDIDATE; the panel seed stays the draft's item key)
LIMIT_JOBS = None         # set to a small number (e.g. 2) for a quick trial run; None = all 24 drafts

# ===== Fixed by Kevin's handoff (do not change) =====
# Prompt, seeds, token cap and sampling settings are read from the panel file itself, so they match his runs.
PANEL_FILE = "FROZEN_DIAGNOSTIC_PANEL.jsonl"
PANEL_SHA256 = "aa7542f30df0132c2250202fac5669b8855df182ec281e81af7613c00ef19344"
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
assert ARM in ("checkpoint250", "base"), "ARM must be 'checkpoint250' or 'base'"
assert VARIANT in ("control", "length_hint"), "VARIANT must be 'control' or 'length_hint'"
assert isinstance(CANDIDATE, int) and CANDIDATE >= 0, "CANDIDATE must be 0, 1, 2, ..."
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
print("Drive folder:", ROOT)
print([p.name for p in sorted(ROOT.iterdir())])
''', "drive")

code('''
# Check the GPU and install the pinned libraries (Colab's own torch stays as it is).
# If Colab says "restart session", restart and run again from the top.
import subprocess, sys
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout or "NO GPU: change the runtime type to GPU")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "peft==0.19.1", "transformers>=4.46,<5",
                "bitsandbytes>=0.45", "accelerate>=1.0", "safetensors", "sentencepiece", "huggingface_hub"], check=False)
''', "install")

code('''
import hashlib, json, random, time
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# 1. Find the adapter and prove it is checkpoint 250.
candidates = [ROOT / "checkpoint-250", ROOT]
ADAPTER_SRC = next((p for p in candidates if (p / "adapter_model.safetensors").is_file()), None)
assert ADAPTER_SRC is not None, "adapter_model.safetensors not found in the Drive folder"
need = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
missing = [n for n in need if not (ADAPTER_SRC / n).is_file()]
assert not missing, f"missing adapter files: {missing}"
got = sha256_file(ADAPTER_SRC / "adapter_model.safetensors")
assert got == ADAPTER_SHA256, f"adapter hash mismatch: {got}"
print("adapter OK:", ADAPTER_SRC, "sha256", got[:16], "...")

# 2. Check Kevin's panel file.
DATA = ROOT / "data"
assert (DATA / PANEL_FILE).is_file(), f"{PANEL_FILE} not found in {DATA}"
got = sha256_file(DATA / PANEL_FILE)
assert got == PANEL_SHA256, f"panel hash mismatch ({got[:16]}...)"
print("panel file OK:", PANEL_FILE)
''', "verify")

code('''
# 3. Read the panel. Everything about how to prompt and decode comes from the panel rows.
PANEL = [json.loads(line) for line in open(DATA / PANEL_FILE, encoding="utf-8") if line.strip()]
assert len(PANEL) == 12, f"expected 12 panel rows, found {len(PANEL)}"
assert all(row["split"] == "validation" for row in PANEL), "panel must contain validation titles only"
assert all(row["retrieval"] == "off" for row in PANEL), "this notebook is the retrieval-off control"
settings = {json.dumps([r["max_new_tokens"], r["temperature"], r["top_p"], r["repetition_penalty"], r["seeds"]]) for r in PANEL}
assert len(settings) == 1, "panel rows disagree on decoding settings"
MAX_NEW_TOKENS, TEMPERATURE, TOP_P, REPETITION_PENALTY = (PANEL[0][k] for k in
    ("max_new_tokens", "temperature", "top_p", "repetition_penalty"))
SEEDS = PANEL[0]["seeds"]
JOBS = [(row, seed) for row in PANEL for seed in SEEDS]
if LIMIT_JOBS:
    JOBS = JOBS[:LIMIT_JOBS]
print(f"panel: {len(PANEL)} validation titles x seeds {SEEDS} = {len(JOBS)} drafts")
print(f"decoding: temperature {TEMPERATURE}, top-p {TOP_P}, repetition penalty {REPETITION_PENALTY}, max_new_tokens {MAX_NEW_TOKENS}")
for row in PANEL:
    print(" ", row["id"], "|", row["title"][:90])
''', "panel")

code('''
# The adapter's tokenizer_config.json was written by Transformers 5 ("TokenizersBackend"). Kevin's package pins
# Transformers below 5, so AutoTokenizer can fail on it. Fall back to the standard fast tokenizer on a patched COPY
# (the same tokenizer.json and chat template; the Drive original is never changed).
import shutil


def load_tokenizer(folder):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    folder = Path(folder)
    try:
        return AutoTokenizer.from_pretrained(folder)
    except Exception as err:
        print(f"AutoTokenizer could not read the saved tokenizer ({type(err).__name__}); using PreTrainedTokenizerFast on a patched copy")
        patched = Path(str(folder) + "_tokenizer_patched")
        patched.mkdir(exist_ok=True)
        for name in ("tokenizer.json", "chat_template.jinja"):
            shutil.copy2(folder / name, patched / name)
        cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
        cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        for key in ("backend", "from_slow", "is_local"):      # v5-only or conversion flags
            cfg.pop(key, None)
        (patched / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        tok = PreTrainedTokenizerFast.from_pretrained(patched)
        assert tok.eos_token == "<|eot_id|>" and tok.chat_template, "patched tokenizer is missing its eos token or chat template"
        return tok
''', "tokenizer_helper")

code('''
# 4. Load the model the way Kevin's package does (Transformers + PEFT + bitsandbytes, 4-bit).
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

RUN = RUN_NAME or ((ARM if VARIANT == "control" else f"{ARM}_{VARIANT}") + (f"_c{CANDIDATE}" if CANDIDATE else ""))
OUT = ROOT / "outputs" / RUN
OUT.mkdir(parents=True, exist_ok=True)

if "model" in globals() and globals().get("LOADED_ARM") != ARM:
    # The arm changed since the last load (e.g. checkpoint250 -> base): drop the old model so the adapter state is right.
    import gc
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("arm changed: reloading the model")

if "model" not in globals():
    assert torch.cuda.is_available(), "No GPU. Runtime > Change runtime type > GPU, then run again."
    WORK = Path("/content/adapter_copy")
    WORK.mkdir(exist_ok=True)
    for name in need + ["README.md"]:
        if (ADAPTER_SRC / name).is_file():
            shutil.copy2(ADAPTER_SRC / name, WORK / name)
    cfg = json.loads((WORK / "adapter_config.json").read_text(encoding="utf-8"))
    assert int(cfg["r"]) == 16 and int(cfg["lora_alpha"]) == 32, "adapter config is not r=16, alpha=32"
    cfg["base_model_name_or_path"] = BASE_MODEL_ID      # the original points at a Windows path
    cfg["revision"] = BASE_REVISION
    (WORK / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\\n", encoding="utf-8")

    compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute)
    tokenizer = load_tokenizer(WORK)                    # same chat template for both arms
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION,
                                                 quantization_config=quant, device_map="auto")
    if ARM == "checkpoint250":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, WORK)
    model.eval()
    LOADED_ARM = ARM
    print("loaded:", ARM, "| GPU:", torch.cuda.get_device_name(0))
''', "load")

code('''
# 5. Generate. One draft at a time, saved to Drive after each one. Re-running the cell resumes where it stopped.
import torch

DRAFTS = OUT / "drafts.jsonl"

# Guard: a "base" run must have NO adapter attached, a "checkpoint250" run must have one. Prevents mislabelled drafts.
ADAPTER_ACTIVE = hasattr(model, "peft_config")
assert ADAPTER_ACTIVE == (ARM == "checkpoint250"), (
    f"ARM is {ARM!r} but the loaded model has adapter={ADAPTER_ACTIVE}. Restart the session (Runtime > Restart session) and run all again.")


def job_id(row, seed):
    return f"{row['id']}|seed{seed}" + (f"|c{CANDIDATE}" if CANDIDATE else "")


def sample_seed(seed):
    return seed + 1000 * CANDIDATE


# The control uses the panel prompt untouched. The length_hint variant adds Kevin's own wording from his medium grid
# ("Write the post itself in about N words, with no title line") and stops when a website footer starts.
FOOTER_STOPS = ["\\nMore here", "\\nMore Here", "\\nA related post here", "\\nA related deep dive here", "\\nMore on that here", "\\n(Note: an updated", "\\n(note: an updated", "\\n(Note: An updated"]


def make_prompt(row):
    prompt = row["prompt"]
    if VARIANT == "length_hint":
        prompt = prompt.rstrip()
        if prompt[-1] not in ".?!":
            prompt += "."
        prompt += f" Write the post itself in about {LENGTH_WORDS} words, with no title line."
    return prompt


done = set()
if DRAFTS.exists():
    done = {json.loads(line)["id"] for line in open(DRAFTS, encoding="utf-8") if line.strip()}
print(f"{len(done)} of {len(JOBS)} drafts already saved in {DRAFTS}")


def stop_ids(tok):
    ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        ids.add(eot)
    return [i for i in ids if i is not None]


def write_draft(row, seed):
    prompt = make_prompt(row)                   # Kevin's exact one-line prompt (plus the hint in the length_hint variant)
    text_in = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)
    enc = tokenizer(text_in, return_tensors="pt", add_special_tokens=False).to(model.device)
    torch.manual_seed(sample_seed(seed))
    started = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                             top_p=TOP_P, repetition_penalty=REPETITION_PENALTY, eos_token_id=stop_ids(tokenizer),
                             pad_token_id=tokenizer.eos_token_id,
                             **({"stop_strings": FOOTER_STOPS, "tokenizer": tokenizer} if VARIANT == "length_hint" else {}))
    new_ids = out[0][enc["input_ids"].shape[1]:]
    hit_stop = bool(len(new_ids)) and int(new_ids[-1]) in stop_ids(tokenizer)
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    hit_footer = (not hit_stop) and VARIANT == "length_hint" and any(text.endswith(x.strip()) or x.strip() in text[-60:] for x in FOOTER_STOPS)
    return {
        "id": job_id(row, seed), "panel_id": row["id"], "group_id": row["group_id"], "title": row["title"],
        "arm": ARM, "prompt": prompt, "text": text, "words": len(text.split()), "new_tokens": int(len(new_ids)),
        "stop_reason": "eos" if hit_stop else ("footer_stop" if hit_footer else "length_cap"),
        "variant": VARIANT, "length_words": LENGTH_WORDS if VARIANT == "length_hint" else None,
        "max_new_tokens": MAX_NEW_TOKENS, "seed": seed, "candidate": CANDIDATE, "sample_seed": sample_seed(seed),
        "temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY,
        "seconds": round(time.time() - started, 1),
        "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION,
        "adapter_sha256": ADAPTER_SHA256 if ARM == "checkpoint250" else None,
        "adapter_active": ADAPTER_ACTIVE,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


for position, (row, seed) in enumerate(JOBS):
    if job_id(row, seed) in done:
        continue
    result = write_draft(row, seed)
    with open(DRAFTS, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\\n")
        handle.flush()
    print(f"[{position + 1}/{len(JOBS)}] {result['words']} words, {result['new_tokens']} tokens, {result['stop_reason']}, {result['seconds']} s | {row['title'][:55]} (seed {seed})")
print("finished generating")
''', "generate")

code('''
# 6. Summary and a manifest that records exactly how the drafts were made.
import statistics
rows = [json.loads(line) for line in open(DRAFTS, encoding="utf-8") if line.strip()]
words = [r["words"] for r in rows]
print(f"{len(rows)} drafts | words min/median/max: {min(words)}/{int(statistics.median(words))}/{max(words)}")
print("stopped at the token cap:", sum(r["stop_reason"] == "length_cap" for r in rows), "of", len(rows),
      "| stopped at a footer:", sum(r["stop_reason"] == "footer_stop" for r in rows))
manifest = {
    "run": RUN, "arm": ARM, "panel_file": PANEL_FILE, "panel_sha256": PANEL_SHA256,
    "panel_ids": [r["id"] for r in PANEL], "seeds": SEEDS, "n_drafts": len(rows),
    "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY,
                 "max_new_tokens": MAX_NEW_TOKENS},
    "variant": VARIANT, "length_words": LENGTH_WORDS if VARIANT == "length_hint" else None,
    "footer_stop_strings": FOOTER_STOPS if VARIANT == "length_hint" else None,
    "candidate": CANDIDATE, "sample_seeds": [sample_seed(s) for s in SEEDS],
    "prompt_source": "panel rows (Kevin's one-line prompt, retrieval off)" + (
        f", plus ' Write the post itself in about {LENGTH_WORDS} words, with no title line.'" if VARIANT == "length_hint" else ""),
    "base_model": BASE_MODEL_ID, "base_revision": BASE_REVISION,
    "adapter_sha256": ADAPTER_SHA256 if ARM == "checkpoint250" else None,
    "split_used": "validation only (panel file); the 32-topic test was never read",
    "metrics": None,
    "limitations": [
        "Transformers/PEFT load, not a replay of the Unsloth training kernel (not verified token for token).",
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

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "01_generate_drafts.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", len(CELLS), "cells")
