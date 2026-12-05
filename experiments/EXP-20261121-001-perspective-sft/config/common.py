"""Constants for the perspective-supervision pilot. Checkpoint 250 is read-only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
PROMPT = "Write a blog post in the style of Jason Lemkin about: {title}"
# Frozen before any score: auxiliary examples are not repeated, and they may not exceed this share of supervised tokens.
MAX_AUX_SHARE = 0.20
MIN_RETAINED = 40
MIN_PER_STRATUM = 12
CORE_ARTICLES = 192
SEED = 250
