"""Keep content-matched pairs. Drop copies, off-topic neutrals, and short texts."""
from __future__ import annotations

import json
import re
from collections import Counter

from common import EXP, MAX_PAIR_WORDS, MIN_PAIR_WORDS, MIN_RETAINED

STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "your", "you", "is", "are", "what", "how", "why", "dear", "saastr"}


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", (text or "").lower())


def grams(tokens: list[str], n: int = 12) -> set[str]:
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


def first_words(text: str, count: int) -> str:
    return " ".join((text or "").split()[:count])


def main() -> None:
    sources = {row["id"]: row for row in (json.loads(line) for line in (EXP / "FROZEN_ACTIVATION_SOURCES.jsonl").read_text(encoding="utf-8").splitlines())}
    neutrals = {row["id"]: row for row in (json.loads(line) for line in (EXP / "raw" / "neutral.jsonl").read_text(encoding="utf-8").splitlines())}
    kept = []
    dropped = []
    for source_id, source in sources.items():
        neutral = neutrals.get(source_id)
        if neutral is None:
            dropped.append({"id": source_id, "reason": "missing_neutral"})
            continue
        authentic_words = words(source["authentic"])
        neutral_words = words(neutral["neutral"])
        title_words = [token for token in words(source["title"]) if len(token) > 3 and token not in STOP]
        reason = None
        if len(neutral_words) < MIN_PAIR_WORDS or len(authentic_words) < MIN_PAIR_WORDS:
            reason = "too_short"
        elif neutral["neutral"].lower().startswith("dear saastr"):
            reason = "neutral_uses_author_opening"
        elif grams(neutral_words) & grams(authentic_words):
            reason = "copied_12gram"
        elif title_words and sum(token in neutral_words for token in title_words) / len(title_words) < 0.2:
            reason = "neutral_misses_title"
        if reason:
            dropped.append({"id": source_id, "reason": reason})
            continue
        limit = min(MAX_PAIR_WORDS, len(source["authentic"].split()), len(neutral["neutral"].split()))
        kept.append({
            "id": source_id,
            "group_id": source["group_id"],
            "stratum": source["stratum"],
            "title": source["title"],
            "x": source["title"],
            "authentic": first_words(source["authentic"], limit),
            "neutral": first_words(neutral["neutral"], limit),
            "matched_words": limit,
        })
    report = {
        "candidates": len(sources),
        "retained": len(kept),
        "dropped": dict(Counter(row["reason"] for row in dropped)),
        "strata": dict(Counter(row["stratum"] for row in kept)),
        "mean_matched_words": round(sum(row["matched_words"] for row in kept) / len(kept), 1) if kept else 0,
        "adequate": len(kept) >= MIN_RETAINED,
        "human_approved": False,
    }
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / "pair_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (EXP / "raw" / "retained_pairs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
    print(json.dumps(report))
    if not report["adequate"]:
        raise SystemExit("pair gate failed")


if __name__ == "__main__":
    main()
