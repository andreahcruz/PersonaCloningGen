"""Shared frozen-panel helpers. The October metric modules are imported, not edited."""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from eval_tools.bootstrap_ci import summarize_paired
from eval_tools.voice_fixed import fixed_length_distance
from host_finetune.train_only_index import longest_shared_word_span
from host_finetune.voice_distance import (
    FEATURE_NAMES,
    PERSPECTIVE_FEATURE_NAMES,
    reference_profile,
    style_distance,
    style_features,
)

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
VAL_SAMPLE = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
TEST_SAMPLE = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
PRIOR_GEN = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/validation_generations.jsonl"
PERSONA = ROOT / "data/persona_profile.json"
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"

ONE_LINE = "Write a blog post in the style of Jason Lemkin about: {title}"
WINDOW = 4096
MAX_NEW_TOKENS = 768
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.15
SEED_BASE = 20261120
BOOT_SEED = 20261120
DEV_N = 8
CONFIRM_N = 8
CAL_N = 24
STYLE_MARGIN = 0.05
EXEMPLAR_WORDS = 120
TYPICAL_POOL = 40
MIN_UNIQUE_EXEMPLARS = 6

STOP = {
    "the", "a", "an", "of", "to", "and", "in", "that", "it", "for", "you", "your",
    "we", "i", "is", "are", "was", "be", "this", "but", "not", "on", "do", "what",
    "how", "with", "from", "as", "at", "or", "by", "if", "they", "their", "about",
    "can", "will", "just", "than", "then", "so", "its", "our", "my",
}
WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
MOVE_Q = re.compile(r"\?")
MOVE_CONTRAST = re.compile(r"\b(?:but|however|instead|rather|trade-?off)\b", re.I)
MOVE_ADVICE = re.compile(r"\b(?:should|shouldn't|don't|do not)\b", re.I)
MOVE_EXAMPLE = re.compile(r"\b(?:for example|for instance)\b", re.I)
GENERIC = (
    "In today's rapidly evolving business landscape, leaders should consider {title}. "
    "Organizations can leverage cross-functional synergy to drive sustainable growth and "
    "operational excellence. This overview outlines key considerations, best practices, and "
    "strategic takeaways for stakeholders. It is important to align people, process, and "
    "technology. In conclusion, a proactive approach will position the company for long-term success."
)
FLEXIBLE_FORMAT = (
    "Format profile, flexible:\n"
    "Write one blog essay. A length around 400 to 800 words is enough. Paragraphs are enough. "
    "A list or a question is optional. Do not require a TLDR, a fixed number of headings, "
    "hashtags, or a related-posts footer."
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokens(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def content_words(text: str) -> list[str]:
    return [word.lower() for word in tokens(text) if word.lower() not in STOP and len(word) > 2]


def jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def title_recall(title: str, body: str) -> float:
    wanted = content_words(title)
    if not wanted:
        return 0.0
    present = set(content_words(body))
    return sum(word in present for word in wanted) / len(wanted)


def sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENT_SPLIT.split(text or "") if part.strip()]
    return parts or ([text.strip()] if (text or "").strip() else [])


def move_label(sentence: str) -> str:
    if MOVE_Q.search(sentence):
        return "question"
    if MOVE_CONTRAST.search(sentence):
        return "contrast"
    if MOVE_ADVICE.search(sentence):
        return "advice"
    if MOVE_EXAMPLE.search(sentence):
        return "example"
    return "other"


def transition_counts(text: str) -> Counter:
    labels = [move_label(sentence) for sentence in sentences(text)]
    counts: Counter = Counter()
    for left, right in zip(labels, labels[1:]):
        counts[f"{left}>{right}"] += 1
    if not counts and labels:
        counts["other>other"] += 1
    return counts


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    dot = sum(left.get(key, 0.0) * right.get(key, 0.0) for key in keys)
    na = sum(value * value for value in left.values()) ** 0.5
    nb = sum(value * value for value in right.values()) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def char_grams(text: str) -> dict[str, float]:
    letters = re.sub(r"[^a-z]", "", (text or "").lower())
    counts: Counter = Counter(letters[i : i + 3] for i in range(max(len(letters) - 2, 0)))
    total = sum(counts.values()) or 1
    return {key: value / total for key, value in counts.items()}


def mean_vector(rows: list[dict[str, float]]) -> dict[str, float]:
    totals: Counter = Counter()
    for row in rows:
        totals.update(row)
    n = max(len(rows), 1)
    return {key: value / n for key, value in totals.items()}


def first_words(text: str, n: int) -> str:
    return " ".join((text or "").split()[:n])


def word_count(text: str) -> int:
    return len((text or "").split())


def sentence_final(text: str) -> bool:
    return bool(re.search(r"[.!?…][\"'”’)\]]*$", (text or "").rstrip()))


def repeated_sentence_rate(text: str) -> float:
    rows = [re.sub(r"\s+", " ", sentence.lower()) for sentence in sentences(text)]
    if not rows:
        return 0.0
    counts = Counter(rows)
    return sum(count - 1 for count in counts.values() if count > 1) / len(rows)


def adjacent_coherence(text: str) -> float:
    rows = sentences(text)
    if len(rows) < 2:
        return 0.0
    scores = [jaccard(content_words(left), content_words(right)) for left, right in zip(rows, rows[1:])]
    return statistics.fmean(scores)


def shared_ngram(left: str, right: str, n: int) -> bool:
    left_words = [word.lower() for word in (left or "").split()]
    right_words = [word.lower() for word in (right or "").split()]
    right_grams = {
        tuple(right_words[i : i + n]) for i in range(max(len(right_words) - n + 1, 0))
    }
    return any(
        tuple(left_words[i : i + n]) in right_grams
        for i in range(max(len(left_words) - n + 1, 0))
    )


def pairwise_style(left: str, right: str, profile: dict) -> float | None:
    fa, fb = style_features(left), style_features(right)
    scores = []
    for name, stats in profile.items():
        stdev = stats["stdev"]
        if stdev <= 0:
            continue
        scores.append(abs(fa[name] - fb[name]) / stdev)
    return statistics.fmean(scores) if scores else None


def october_bundle(text: str, style_profile: dict, perspective_profile: dict) -> dict:
    full = style_distance(text, style_profile)
    fixed_100, status_100 = fixed_length_distance(text, 100, lambda item: style_distance(item, style_profile))
    fixed_200, status_200 = fixed_length_distance(text, 200, lambda item: style_distance(item, style_profile))
    return {
        "october_style": full,
        "october_style_100": fixed_100,
        "october_style_100_status": status_100,
        "october_style_200": fixed_200,
        "october_style_200_status": status_200,
        "october_perspective": style_distance(text, perspective_profile),
        "words": word_count(text),
        "sentence_final": sentence_final(text),
        "repeated_sentence_rate": repeated_sentence_rate(text),
        "adjacent_coherence": adjacent_coherence(text),
    }


def transition_distance(text: str, centroid: dict[str, float]) -> float:
    counts = transition_counts(text)
    total = sum(counts.values()) or 1
    vector = {key: value / total for key, value in counts.items()}
    return 1.0 - cosine(vector, centroid)


def char_distance(text: str, centroid: dict[str, float]) -> float:
    return 1.0 - cosine(char_grams(text), centroid)


def paired(diffs: list[float], seed: int = BOOT_SEED) -> dict:
    return summarize_paired(diffs, n_boot=4000, n_perm=4000, seed=seed)


def load_profiles() -> tuple[dict, dict, list[str]]:
    from host_finetune.voice_distance import load_reference_texts

    refs = load_reference_texts(40)["blog"]
    if len(refs) < 4:
        raise RuntimeError(f"October blog reference posts are {len(refs)}")
    return (
        reference_profile(refs, FEATURE_NAMES),
        reference_profile(refs, PERSPECTIVE_FEATURE_NAMES),
        refs,
    )
