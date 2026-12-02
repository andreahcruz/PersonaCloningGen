"""Builds ../notebooks/08_musk_eval.ipynb: generate with each model, score with the Musk evaluator, show charts (Colab).

    python -X utf8 build_notebook_eval.py
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text, name):
    CELLS.append({"cell_type": "code", "metadata": {"name": name}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Musk evaluation: does the model sound like Elon? (generate, score, charts)

1. Each model in `MODELS` writes one post for every evaluation brief (the base model, plus any LoRA/QLoRA adapter
   such as Pukhraj's DPO adapter). Same chat template, same sampling, same seeds for every model.
2. The Musk evaluator scores every post:
   - **style**: does it sound like Elon (a tweet classifier, with topic words hidden)
   - **content**: does it say what his real tweet said (the real tweet is never shown to a model)
   - **gates**: length, "Here is a tweet:" wrappers, copying the brief or his training tweets
3. Charts and an example table appear below and are saved to Drive.

**Before running:** upload `musk_eval_bundle.zip` to `My Drive/colab research/musk_dpo/`, and put each adapter folder
somewhere on Drive (set its path in `MODELS`). Use the **val** prompts while trying things. Use **test** and
**chrono_test** only once, for the final comparison. If the session drops, run all again: finished outputs are kept.
""")

code('''
# ===== Settings you may change =====
DRIVE_FOLDER = "colab research"
SPLIT = "val"            # "val" while developing | "test" and "chrono_test" only for the final comparison
MODELS = {               # name -> None for the base model, or the adapter folder (relative to the Drive folder, or absolute)
    "base": None,
    "dpo": "musk_dpo/adapters/dpo_adapter",
}
COMPARE = ("base", "dpo")   # paired comparison: second minus first
LIMIT = None             # e.g. 10 for a quick trial; None = every prompt
RUN_NAME = None          # None = musk_eval_<SPLIT>
''', "settings")

code('''
from pathlib import Path
try:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive") / DRIVE_FOLDER
except ImportError:                      # the local self-test sets ROOT itself
    ROOT = Path(globals().get("ROOT", "."))
assert ROOT.is_dir(), f"Drive folder not found: {ROOT}"
assert SPLIT in ("val", "test", "chrono_test"), SPLIT
if SPLIT != "val":
    print(f"NOTE: {SPLIT} is for the final comparison only. Do not use it to choose settings or checkpoints.")
OUT = ROOT / "outputs" / (RUN_NAME or f"musk_eval_{SPLIT}")
OUT.mkdir(parents=True, exist_ok=True)
print("results go to", OUT)
''', "drive")

code('''
import subprocess, sys
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout or "no GPU: generation will be very slow")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.46,<5", "bitsandbytes>=0.45", "accelerate>=1.0",
                "peft>=0.13", "sentence-transformers>=3", "safetensors", "sentencepiece"], check=False)
''', "install")

code('''
# Unpack the bundle and check every file against its manifest.
import hashlib, json, sys, zipfile
BUNDLE = ROOT / "musk_dpo" / "musk_eval_bundle.zip"
WORK = Path(globals().get("WORK_DIR", "/content/musk_eval"))
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall(WORK)
manifest = json.loads((WORK / "bundle_manifest.json").read_text(encoding="utf-8"))
bad = [f for f, h in manifest.items() if hashlib.sha256((WORK / f).read_bytes()).hexdigest() != h]
assert not bad, f"bundle files changed: {bad}"
sys.path.insert(0, str(WORK / "evaluator"))
PROMPTS = {json.loads(l)["id"]: json.loads(l) for l in open(WORK / "eval" / f"eval_prompts_{SPLIT}.jsonl", encoding="utf-8")}
REFS = {json.loads(l)["id"]: json.loads(l)["reference"] for l in open(WORK / "eval" / "eval_refs.jsonl", encoding="utf-8")}
IDS = sorted(PROMPTS)[:LIMIT] if LIMIT else sorted(PROMPTS)
print(f"bundle OK ({len(manifest)} files) | {SPLIT}: {len(IDS)} prompts")
''', "bundle")

code('''
# Generate. The base model is loaded once (4-bit); adapters are added on top of it. Outputs are saved after every
# post, so a re-run continues where it stopped.
import time
import generate_eval_outputs as G


def adapter_path(p):
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


for name, path in MODELS.items():
    ap = adapter_path(path)
    assert ap is None or (ap / "adapter_config.json").exists(), f"{name}: no adapter_config.json in {ap}"

if "base_model" not in globals():
    base_model, tok = G.load(G.BASE_MODEL, G.BASE_REVISION, None)
peft_model = globals().get("peft_model")
OUTPUTS = {}
order = [n for n, p in MODELS.items() if p is None] + [n for n, p in MODELS.items() if p is not None]
for name in order:
    ap = adapter_path(MODELS[name])
    f = OUT / f"{name}.jsonl"
    done = {json.loads(l)["id"]: json.loads(l) for l in open(f, encoding="utf-8")} if f.exists() else {}
    if ap is not None:
        from peft import PeftModel
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base_model, str(ap), adapter_name=name).eval()
        elif name not in peft_model.peft_config:
            peft_model.load_adapter(str(ap), adapter_name=name)
        peft_model.set_adapter(name)
        model = peft_model
    else:
        model = base_model
    todo = [i for i in IDS if i not in done]
    print(f"{name}: {len(done)} done, {len(todo)} to write")
    with open(f, "a", encoding="utf-8") as h:
        for k, i in enumerate(todo):
            t0 = time.time()
            if ap is None and peft_model is not None:
                with peft_model.disable_adapter():
                    text, n_new = G.generate(peft_model, tok, PROMPTS[i]["prompt"], G.SEED + IDS.index(i))
            else:
                text, n_new = G.generate(model, tok, PROMPTS[i]["prompt"], G.SEED + IDS.index(i))
            row = {"id": i, "split": SPLIT, "model": name, "adapter": str(ap) if ap else None, "output": text,
                   "new_tokens": n_new, "seconds": round(time.time() - t0, 2), "decoding": G.DECODING, "seed": G.SEED + IDS.index(i)}
            h.write(json.dumps(row, ensure_ascii=False) + "\\n")
            h.flush()
            done[i] = row
            if k % 20 == 0:
                print(f"  [{name} {k + 1}/{len(todo)}] {text[:100]!r}", flush=True)
    OUTPUTS[name] = [done[i] for i in IDS if i in done]
print("generation finished:", {n: len(v) for n, v in OUTPUTS.items()})
''', "generate")

code('''
# Score every output (style, content, gates) and compare the two models in COMPARE.
from musk_eval import Scorer, evaluate
prompts_used = {i: PROMPTS[i] for i in IDS}
if "SCORER" not in globals():
    SCORER = Scorer()
SUMMARY, RESULTS = evaluate(prompts_used, REFS, [(n, OUTPUTS[n]) for n in MODELS], OUT / "results",
                            compare=COMPARE, include_reference=True, prompts_file=f"eval_prompts_{SPLIT}.jsonl", scorer=SCORER)
''', "score")

code('''
# Charts (saved to Drive too) and a few examples side by side.
from IPython.display import Image, display
import eval_charts
files = eval_charts.all_charts(OUT / "results", list(MODELS), COMPARE, prompts_used, REFS)
for f in files:
    display(Image(filename=str(f)))
if COMPARE:
    import pandas as pd
    pd.set_option("display.max_colwidth", 220)
    display(eval_charts.examples_table([dict(model=n, **s) for n, sc in RESULTS.items() for s in sc], prompts_used, REFS, *COMPARE))
print("charts saved in", OUT / "results" / "charts")
''', "charts")

code('''
# Plain-language readout.
def line(name):
    s = SUMMARY["models"][name]
    return (f"{name:24s} sounds like Elon {s['p_musk_style_mean_all']:.2f} | content match {s['sim_to_reference_mean_all']:.2f}"
            f" | says the same (NLI) {s['entail_max_mean_all']:.2f} | passed gates {s['eligible']}/{s['n']}")
for n in list(MODELS) + ["REFERENCE_real_tweets"]:
    print(line(n))
if COMPARE and SUMMARY.get("paired"):
    a, b = COMPARE
    r = SUMMARY["paired"]["p_musk_style"]
    c = SUMMARY["paired"]["sim_to_reference"]
    sig = r["ci_low"] is not None and (r["ci_low"] > 0 or r["ci_high"] < 0)
    print()
    print(f"{b} vs {a}, sounds like Elon: {r['mean_diff']:+.3f} (95% {r['ci_low']:+.3f} to {r['ci_high']:+.3f}, p {r['p_value']})"
          + ("  -> a real difference" if sig else "  -> not distinguishable from no change"))
    print(f"{b} vs {a}, content match:   {c['mean_diff']:+.3f} (95% {c['ci_low']:+.3f} to {c['ci_high']:+.3f})"
          + ("  (watch this: sounding like him should not cost the content)" if c['ci_high'] is not None and c['ci_high'] < 0 else ""))
''', "readout")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "accelerator": "GPU", "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "08_musk_eval.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, "with", sum(c["cell_type"] == "code" for c in CELLS), "code cells")
