"""Shared constants for the StyleVector run. Does not modify checkpoint 250."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
# 0-based indexes. The paper's "around layer 15 and beyond" on a 32-layer model.
LAYERS = (15, 23)
ALPHAS = (0.5, 1.0)
PROMPT = "Write a blog post in the style of Jason Lemkin about: {title}"
NEUTRAL_PROMPT = "Write a blog post about: {title}"
MAX_PAIR_WORDS = 400
MIN_PAIR_WORDS = 80
MIN_RETAINED = 12


def llama_layers(model):
    """Find the decoder stack on a plain or PEFT-wrapped Unsloth Llama."""
    node = model
    seen = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if hasattr(node, "layers"):
            return node.layers
        nxt = getattr(node, "model", None)
        if nxt is None:
            nxt = getattr(node, "base_model", None)
        node = nxt
    raise RuntimeError(f"no decoder layers on {type(model)}")
