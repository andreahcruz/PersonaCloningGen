"""Shared identities for the medium-aware pipeline. Does not train."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED_ADAPTER = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
EXECUTION = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
PAIRS = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/pairs.jsonl"
CLEANED = ROOT / "data/cleaned"
PERSONA_PATH = ROOT / "data/persona_profile.json"
FORMAT_SPECS = ROOT / "formats/format_specs.yaml"
CHROMA_DIR = ROOT / "host_finetune/output/chroma_lemkin_train_only"
CHROMA_COLLECTION = "lemkin_train_only"
LIGHTRAG_SNAPSHOT = ROOT / "artifacts/lightrag/model_f/storage_expand_v1_snapshot"
LIGHTRAG_COPY = EXP / "raw/lightrag_query_copy"
CAMPAIGN = ROOT / "research_campaign"
EOS_IDS = [128001, 128008, 128009]
PAD_ID = 128009
PANEL_IDS = ["development:00", "development:04", "development:06"]
SMOKE = [
    ("x", "development:00"),
    ("linkedin", "development:04"),
    ("blog", "development:06"),
]
DECODE = {
    "A": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15},
    "B": {"temperature": 0.6, "top_p": 0.9, "repetition_penalty": 1.15},
    "C": {"temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.15},
    "D": {"temperature": 0.7, "top_p": 0.85, "repetition_penalty": 1.15},
    "E": {"temperature": 0.7, "top_p": 0.95, "repetition_penalty": 1.15},
    "F": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.20},
}

BLOG_INSTRUCTION = "Write a blog post in the style of Jason Lemkin about: {title}"
X_HISTORICAL = "Write an X post in the style of Jason Lemkin about: a sharp SaaS observation"
LINKEDIN_HISTORICAL = "Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway"
X_TOPIC = "Write an X post in the style of Jason Lemkin about: {topic}"
LINKEDIN_TOPIC = "Write a LinkedIn post in the style of Jason Lemkin about: {topic}"
OPENING_INSTRUCTION = "Write only the opening section, in the style of Jason Lemkin, of a blog post about: {title}"
CONTINUATION_STEM = "Continue this blog post in the style of Jason Lemkin about: "

CEILING_LADDER = [64, 96, 128, 160, 192, 256, 384, 512, 768, 1024, 1536, 2008, 3072, 4096, 6144, 8192]
PLATFORM_CHAR_LIMITS = {"x": 280, "linkedin": 3000, "blog": None}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_panel() -> dict[str, dict]:
    """Development rows for the frozen three-title panel only."""
    wanted = set(PANEL_IDS)
    found = {}
    with TOPICS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_id = row.get("prompt_id")
            if prompt_id not in wanted:
                continue
            if row.get("stage") != "development":
                raise SystemExit(f"{prompt_id} is not a development row")
            found[prompt_id] = {
                "prompt_id": prompt_id,
                "title": row["title"],
                "group_id": row["group_id"],
                "seed": int(row["seed"]),
                "stratum": row.get("stratum"),
                "id": row.get("id"),
            }
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"missing development topics: {sorted(missing)}")
    return found


def application_instruction(medium: str, title: str) -> str:
    """User-turn text for a requested topic.

    Blog keeps the historical instruction. X and LinkedIn use an explicit
    topic-conditioned deviation from the single historical prompt.
    """
    if medium == "blog":
        return BLOG_INSTRUCTION.format(title=title)
    if medium == "x":
        return X_TOPIC.format(topic=title)
    if medium == "linkedin":
        return LINKEDIN_TOPIC.format(topic=title)
    raise ValueError(medium)


def historical_instruction(medium: str, title: str) -> str:
    if medium == "blog":
        return BLOG_INSTRUCTION.format(title=title)
    if medium == "x":
        return X_HISTORICAL
    if medium == "linkedin":
        return LINKEDIN_HISTORICAL
    raise ValueError(medium)


def quantiles(values: list[float | int]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    def pick(fraction: float) -> float:
        if len(ordered) == 1:
            return float(ordered[0])
        position = fraction * (len(ordered) - 1)
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        weight = position - low
        return float(ordered[low] * (1 - weight) + ordered[high] * weight)
    return {
        "n": len(ordered),
        "min": float(ordered[0]),
        "p10": round(pick(0.10), 2),
        "p25": round(pick(0.25), 2),
        "p50": round(pick(0.50), 2),
        "p75": round(pick(0.75), 2),
        "p90": round(pick(0.90), 2),
        "p95": round(pick(0.95), 2),
        "p99": round(pick(0.99), 2),
        "max": float(ordered[-1]),
        "mean": round(sum(ordered) / len(ordered), 2),
    }


def candidate_ceiling(token_stats: dict | None) -> int | None:
    """Smallest ladder step at or above the authentic token p95. Not the maximum."""
    if not token_stats:
        return None
    target = float(token_stats["p95"])
    for step in CEILING_LADDER:
        if step >= target:
            return step
    return CEILING_LADDER[-1]
