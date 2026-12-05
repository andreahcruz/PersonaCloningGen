"""Shared data and metrics for the style-first panel.

The October evaluator is imported and not modified. Complementary measures
are computed here and are not folded into one score.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from host_finetune.relabel_continuations import sentence_final
from host_finetune.train_only_index import longest_shared_word_span
from host_finetune.voice_distance import (
    FEATURE_NAMES,
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
    style_distance,
    style_features,
)

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEANED = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
FROZEN_VAL = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
FROZEN_TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
PRIOR_GENERATIONS = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/validation_generations.jsonl"
PERSONA = ROOT / "data/persona_profile.json"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
ONE_LINE = "Write a blog post in the style of Jason Lemkin about: {title}"
WINDOW = 4096
MAX_NEW_TOKENS = 768
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.15
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 298
CONTENT_JACCARD_MAX = 0.08
EXEMPLAR_WORDS = 120
WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
STOP = {
    "that", "this", "with", "from", "your", "have", "will", "what", "when",
    "about", "into", "than", "then", "them", "they", "their", "there", "been",
    "were", "which", "would", "could", "should", "because", "where", "while",
    "after", "before", "these", "those", "just", "more", "most", "some", "such",
    "only", "also", "over", "under", "very", "much", "many", "does", "did",
    "doing", "make", "made", "like", "really", "still", "even", "here", "dear",
    "saastr",
}
GENERIC = (
    "In the current business landscape, organizations should leverage "
    "synergy and best practices to drive sustainable growth. It is important to "
    "consider the key takeaways and align stakeholders around a scalable strategy. "
    "Leaders can unlock value by focusing on innovation, customer centricity, and "
    "operational excellence across the enterprise."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def words(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def first_words(text: str, count: int) -> str:
    return " ".join((text or "").split()[:count])


def content_tokens(text: str) -> list[str]:
    return [
        token.lower()
        for token in words(text)
        if len(token) > 3 and token.lower() not in STOP
    ]


def jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_RE.split(text or "") if part.strip()]
    return parts or ([text.strip()] if (text or "").strip() else [])


def bootstrap_mean(values: list[float], seed: int = BOOTSTRAP_SEED) -> dict:
    if not values:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    point = sum(values) / len(values)
    if len(values) == 1:
        return {"n": 1, "mean": point, "lo": point, "hi": point}
    rng = random.Random(seed)
    means = []
    size = len(values)
    for _ in range(BOOTSTRAP_DRAWS):
        draw = 0.0
        for _index in range(size):
            draw += values[rng.randrange(size)]
        means.append(draw / size)
    means.sort()
    lo = means[int(0.025 * (BOOTSTRAP_DRAWS - 1))]
    hi = means[int(0.975 * (BOOTSTRAP_DRAWS - 1))]
    return {"n": size, "mean": point, "lo": lo, "hi": hi}


def interval_excludes_zero(summary: dict) -> bool:
    lo, hi = summary.get("lo"), summary.get("hi")
    return lo is not None and hi is not None and (hi < 0 or lo > 0)


def load_blogs() -> list[dict]:
    cleaned = [
        json.loads(line)
        for line in CLEANED.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    blogs = []
    mismatches = 0
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog":
            continue
        index = int(row["source_line"]) - 1
        if index < 0 or index >= len(cleaned):
            mismatches += 1
            continue
        source = cleaned[index]
        if (source.get("title") or "").strip() != (row.get("title") or "").strip():
            mismatches += 1
            continue
        body = (source.get("content") or "").strip()
        blogs.append(
            {
                "id": row["id"],
                "group_id": row.get("group_id"),
                "split": row.get("split"),
                "title": row.get("title") or "",
                "authorship": row.get("authorship"),
                "body": body,
                "words": len(body.split()),
                "stratum": "dear_saastr" if (row.get("title") or "").lower().startswith("dear saastr") else "conventional",
            }
        )
    if mismatches:
        raise RuntimeError(f"ledger/cleaned title mismatches: {mismatches}")
    return blogs


def frozen_ids(path: Path) -> set[str]:
    return {row["id"] for row in read_jsonl(path)}


def october_profiles() -> tuple[dict, dict, list[str]]:
    references = load_reference_texts(per_medium=40)["blog"]
    if len(references) < 4:
        raise RuntimeError("October blog reference slice is too small")
    style = reference_profile(references, FEATURE_NAMES)
    perspective = reference_profile(references, PERSPECTIVE_FEATURE_NAMES)
    return style, perspective, references


def z_vector(text: str, profile: dict) -> list[float]:
    features = style_features(text)
    vector = []
    for name in STYLE_FEATURE_NAMES:
        stats = profile[name]
        stdev = stats["stdev"]
        if stdev <= 0:
            vector.append(0.0)
        else:
            vector.append((features[name] - stats["mean"]) / stdev)
    return vector


def cosine(left: list[float], right: list[float]) -> float:
    dot = norm_l = norm_r = 0.0
    for a, b in zip(left, right):
        dot += a * b
        norm_l += a * a
        norm_r += b * b
    if norm_l <= 0 or norm_r <= 0:
        return 0.0
    return dot / math.sqrt(norm_l * norm_r)


def char_grams(text: str, n: int = 4) -> Counter:
    compact = re.sub(r"\s+", " ", (text or "").lower())
    counts: Counter = Counter()
    for index in range(0, max(len(compact) - n + 1, 0)):
        counts[compact[index:index + n]] += 1
    return counts


def cosine_counts(left: Counter, right: Counter) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(value * right.get(key, 0) for key, value in left.items())
    norm_l = math.sqrt(sum(value * value for value in left.values()))
    norm_r = math.sqrt(sum(value * value for value in right.values()))
    if norm_l <= 0 or norm_r <= 0:
        return 0.0
    return dot / (norm_l * norm_r)


def sentence_class(sentence: str) -> str:
    if "?" in sentence:
        return "q"
    if re.search(r"\b(?:but|however|instead|rather|trade-?off)\b", sentence, re.I):
        return "c"
    if re.search(r"\b(?:should|shouldn't|don't|do not)\b", sentence, re.I):
        return "a"
    if re.search(r"\d", sentence):
        return "n"
    return "o"


def rhetorical_bigrams(text: str) -> Counter:
    classes = [sentence_class(sentence) for sentence in sentences(text)]
    counts: Counter = Counter()
    for left, right in zip(classes, classes[1:]):
        counts[f"{left}>{right}"] += 1
    return counts


def distribution(counts: Counter) -> dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {key: value / total for key, value in counts.items()}


def l1(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    return sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)


def local_coherence(text: str) -> float | None:
    parts = sentences(text)
    if len(parts) < 2:
        return None
    scores = [
        jaccard(content_tokens(left), content_tokens(right))
        for left, right in zip(parts, parts[1:])
    ]
    return sum(scores) / len(scores)


def repeat_rate(text: str, width: int = 8) -> float:
    tokens = (text or "").lower().split()
    if len(tokens) < width:
        return 0.0
    counts: Counter = Counter()
    for index in range(len(tokens) - width + 1):
        counts[tuple(tokens[index:index + width])] += 1
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(len(tokens) - width + 1, 1)


def boilerplate_hits(text: str) -> int:
    lowered = (text or "").lower()
    return sum(phrase in lowered for phrase in ("related posts", "subscribe", "newsletter", "click here"))


def per_100(pattern: str, text: str) -> float:
    tokens = (text or "").split()
    if not tokens:
        return 0.0
    return 100 * len(re.findall(pattern, text or "", re.I)) / len(tokens)


def normalize_apostrophes(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'")


def rate_summary(texts: list[str]) -> dict[str, float]:
    def median(values: list[float]) -> float:
        ordered = sorted(values)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2

    normalized = [normalize_apostrophes(text) for text in texts]
    return {
        "contractions_per_100w": median([per_100(r"\b\w+'\w+\b", text) for text in normalized]),
        "second_person_per_100w": median([per_100(r"\b(?:you|your|you're|you've)\b", text) for text in normalized]),
        "questions_per_100w": median([100 * text.count("?") / max(len(text.split()), 1) for text in normalized]),
        "tradeoff_per_100w": median([per_100(r"\b(?:but|however|instead|rather)\b", text) for text in normalized]),
        "words_per_sentence": median(
            [
                len(text.split()) / max(len(sentences(text)), 1)
                for text in normalized
            ]
        ),
    }


def author_centroid_grams(texts: list[str]) -> Counter:
    total: Counter = Counter()
    for text in texts:
        total.update(char_grams(first_words(text, 500)))
    return total


def mean_bigram_distribution(texts: list[str]) -> dict[str, float]:
    total: Counter = Counter()
    for text in texts:
        total.update(rhetorical_bigrams(first_words(text, 500)))
    return distribution(total)


def score_components(
    text: str,
    title: str,
    style_profile: dict,
    perspective_profile: dict,
    gram_centroid: Counter,
    rhetorical_mean: dict[str, float],
    copy_against: str = "",
) -> dict:
    full_style = style_distance(text, style_profile)
    short = first_words(text, 200)
    short_style = style_distance(short, style_profile) if len(short.split()) >= 40 else None
    perspective = style_distance(text, perspective_profile)
    grams = char_grams(first_words(text, 500))
    return {
        "words": len((text or "").split()),
        "october_style": full_style,
        "october_style_first_200": short_style,
        "october_perspective": perspective,
        "char_ngram_distance": 1.0 - cosine_counts(grams, gram_centroid),
        "rhetorical_l1": l1(distribution(rhetorical_bigrams(text)), rhetorical_mean),
        "topic_jaccard": jaccard(content_tokens(title), content_tokens(text)),
        "local_coherence": local_coherence(text),
        "sentence_final": sentence_final(text),
        "repeat_rate": repeat_rate(text),
        "boilerplate_hits": boilerplate_hits(text),
        "shared_12gram": longest_shared_word_span(text, copy_against) if copy_against else 0,
    }
