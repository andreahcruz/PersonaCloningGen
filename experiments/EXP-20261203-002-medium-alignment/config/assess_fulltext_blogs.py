"""Full-text mechanical review of the saved independent blogs.

Does not regenerate drafts and does not edit EXP-20261203-001.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval"
WORD = re.compile(r"[A-Za-z0-9']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has", "its",
    "would", "could", "should", "their", "they", "them", "just", "more", "most", "will",
    "blog", "post", "style", "jason", "lemkin", "write", "saastr",
}


def content_words(text: str) -> list[str]:
    return [word.casefold() for word in WORD.findall(text) if word.casefold() not in STOP and len(word) > 3]


def thirds(text: str) -> tuple[str, str, str]:
    words = text.split()
    if not words:
        return "", "", ""
    size = max(1, len(words) // 3)
    return " ".join(words[:size]), " ".join(words[size: size * 2]), " ".join(words[size * 2:])


def title_hits(title: str, text: str) -> int:
    wanted = set(content_words(title))
    if not wanted:
        return 0
    found = set(content_words(text))
    return len(wanted & found)


def repeated(text: str) -> int:
    words = [word.casefold() for word in WORD.findall(text)]
    grams = [" ".join(words[index:index + 8]) for index in range(max(0, len(words) - 7))]
    counts = Counter(grams)
    return max(counts.values()) if counts else 0


def contradictory_growth(text: str) -> bool:
    percents = [int(value) for value in re.findall(r"(\d{1,3})\s*%", text)]
    return len(set(percents)) >= 2 and max(percents) - min(percents) >= 30


def load_original() -> dict:
    found = {}
    path = PRIOR / "INDEPENDENT_SEMANTIC_ASSESSMENTS.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["medium"] == "blog":
                found[(row["adapter"], row["architecture_id"], row["request_id"])] = row
    quality = {}
    with (PRIOR / "INDEPENDENT_WRITING_QUALITY_ASSESSMENTS.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["medium"] == "blog":
                quality[(row["adapter"], row["architecture_id"], row["request_id"])] = row
    return {"semantic": found, "quality": quality}


def main() -> None:
    original = load_original()
    sample = {row["key"]: row for row in json.loads((PRIOR / "INDEPENDENT_SAMPLE_MANIFEST.json").read_text(encoding="utf-8"))["requests"]}
    rows = []
    with (PRIOR / "raw/generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("medium") != "blog":
                continue
            answer = row.get("answer") or ""
            opening, middle, ending = thirds(answer)
            title = (sample.get(row["key"]) or {}).get("title") or ""
            hits = [title_hits(title, part) for part in (opening, middle, ending)]
            semantic = original["semantic"].get((row["adapter"], row["arm"], row["key"]), {})
            quality = original["quality"].get((row["adapter"], row["arm"], row["key"]), {})
            drift = hits[0] > 0 and hits[1] == 0 and hits[2] == 0
            item = {
                "adapter": row["adapter"],
                "arm": row["arm"],
                "key": row["key"],
                "words": len(WORD.findall(answer)),
                "characters": len(answer),
                "title_hits_by_third": hits,
                "max_repeated_8gram": repeated(answer),
                "wide_percent_spread": contradictory_growth(answer),
                "middle_drift": drift,
                "original_topic": semantic.get("topic_code", ""),
                "original_coherence": quality.get("coherence", ""),
                "original_substance": quality.get("substance", ""),
                "saved_finished": row.get("finished"),
                "ending": ending[-700:],
                "middle": middle[:700],
            }
            item["needs_full_read"] = bool(
                drift or item["max_repeated_8gram"] >= 3 or item["wide_percent_spread"] or not row.get("finished")
            )
            rows.append(item)
    out = EXP / "metrics/fulltext_blog_review.jsonl"
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "blogs": len(rows),
        "needs_full_read": sum(row["needs_full_read"] for row in rows),
        "middle_drift": sum(row["middle_drift"] for row in rows),
        "repeated": sum(row["max_repeated_8gram"] >= 3 for row in rows),
        "percent_spread": sum(row["wide_percent_spread"] for row in rows),
        "by_arm": {f"{adapter}|{arm}|read={flag}": count for (adapter, arm, flag), count in Counter((row["adapter"], row["arm"], row["needs_full_read"]) for row in rows).items()},
    }
    (EXP / "metrics/fulltext_blog_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("blogs", "needs_full_read", "middle_drift", "repeated", "percent_spread")}))


if __name__ == "__main__":
    main()
