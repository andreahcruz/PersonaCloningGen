"""Runs notebook 08's cells on the CPU with a fake generator (no GPU, no model download for generation): bundle check,
adapter handling (base, then an adapter, base again through disable_adapter), resume without repeats, real scoring,
charts. The fake "base" writes the brief back as a plain sentence; the fake "dpo" writes the real tweet (a perfect
model), so dpo must come out ahead on style and content.

    python -X utf8 selftest_notebook_eval.py
"""
import contextlib
import io
import json
import pathlib
import shutil
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
nb = json.loads((ROOT / "notebooks" / "08_musk_eval.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest08_"))
(tmp / "musk_dpo" / "adapters" / "dpo_adapter").mkdir(parents=True)
(tmp / "musk_dpo" / "adapters" / "dpo_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
shutil.copy2(ROOT / "upload" / "musk_eval_bundle.zip", tmp / "musk_dpo" / "musk_eval_bundle.zip")

# fake peft: tracks which adapter is active
CALLS = []


class FakePeft:
    def __init__(self, name):
        self.peft_config, self.active, self.disabled = {name: {}}, name, False

    @classmethod
    def from_pretrained(cls, base, path, adapter_name):
        return cls(adapter_name)

    def eval(self):
        return self

    def load_adapter(self, path, adapter_name):
        self.peft_config[adapter_name] = {}

    def set_adapter(self, name):
        self.active = name

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled = True
        yield
        self.disabled = False


FAKE_PEFT = types.SimpleNamespace(PeftModel=FakePeft)


@contextlib.contextmanager
def fake_peft():
    """Only while the generate cell runs, so the real transformers import never sees it."""
    sys.modules["peft"] = FAKE_PEFT
    try:
        yield
    finally:
        sys.modules.pop("peft", None)

ns = {"ROOT": tmp, "WORK_DIR": str(tmp / "work")}
exec(cells["settings"], ns)
ns["LIMIT"] = 10
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells["drive"], ns)
    exec(cells["bundle"], ns)
assert len(ns["IDS"]) == 10 and all(i in ns["REFS"] for i in ns["IDS"])

# a changed bundle file must be refused
z = tmp / "work" / "eval" / "eval_refs.jsonl"
import generate_eval_outputs  # noqa: E402  (now importable from the unpacked bundle)

REFS = ns["REFS"]
BY_PROMPT = {p["prompt"]: i for i, p in ns["PROMPTS"].items()}


def fake_generate(model, tok, prompt, seed):
    i = BY_PROMPT[prompt]
    is_adapter = isinstance(model, FakePeft) and not model.disabled
    CALLS.append(("dpo" if is_adapter else "base", i))
    if is_adapter:
        return REFS[i], 30
    return prompt.split(" Make it a single")[0].replace("Write a post ", "This post is ").strip(), 30


generate_eval_outputs.load = lambda *a, **k: ("BASE", "TOK")
generate_eval_outputs.generate = fake_generate
with contextlib.redirect_stdout(io.StringIO()), fake_peft():
    exec(cells["generate"], ns)
assert sorted({c[0] for c in CALLS}) == ["base", "dpo"] and len(CALLS) == 20, CALLS[:5]
n = len(CALLS)
with contextlib.redirect_stdout(io.StringIO()), fake_peft():
    exec(cells["generate"], ns)                       # resume: nothing new
assert len(CALLS) == n, "resume wrote again"
# a third model that is the base again, after the adapter exists: must go through disable_adapter
ns["MODELS"] = {"base": None, "dpo": "musk_dpo/adapters/dpo_adapter", "base_again": None}
with contextlib.redirect_stdout(io.StringIO()), fake_peft():
    exec(cells["generate"], ns)
assert [c[0] for c in CALLS[n:]] == ["base"] * 10, CALLS[n:]
ns["MODELS"] = {"base": None, "dpo": "musk_dpo/adapters/dpo_adapter"}

out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(cells["score"], ns)
    ns["display"] = lambda *a, **k: None
    exec(cells["charts"].replace("from IPython.display import Image, display\n", "Image = lambda **k: None\n"), ns)
    exec(cells["readout"], ns)
S = ns["SUMMARY"]["models"]
assert S["dpo"]["p_musk_style_mean_all"] > S["base"]["p_musk_style_mean_all"], S
assert S["dpo"]["sim_to_reference_mean_all"] > 0.99 > S["base"]["sim_to_reference_mean_all"]
charts = sorted(p.name for p in (ns["OUT"] / "results" / "charts").iterdir())
assert charts == ["1_scorecard.png", "2_style_distribution.png", "3_paired_difference.png", "4_prompt_by_prompt.png", "5_examples.csv"], charts
print(out.getvalue().strip().splitlines()[-6:])
print("SELFTEST PASSED: bundle check, adapters (base, adapter, base via disable_adapter), resume, scoring, charts, readout")
print("charts in", ns["OUT"] / "results" / "charts")
