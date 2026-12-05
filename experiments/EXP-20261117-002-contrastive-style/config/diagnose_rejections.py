"""Explain the recorded labels from the saved pairs. Does not rewrite or relabel them."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_pairs import ENTITY_RE, NUMBER_RE, classify, jaccard, sentence_final, shared_run

CONTENT_NUMBER_RE = re.compile(r"\$[\d,]+|\b\d+(?:\.\d+)?%|\b(?:19|20)\d{2}\b|\b\d{2,}(?:\.\d+)?\b")
SENTENCE_START_RE = re.compile(r"(?:^|[.!?…]\s+|\n+)([A-Z][A-Za-z0-9&.'-]*)")
STOP_CAPS = {"The", "This", "That", "These", "Those", "There", "Then", "When", "What", "With", "From", "Your", "Have", "They", "Just", "Some", "Most", "Many", "But", "And", "For", "Not", "You", "Our", "How", "Why", "Who", "Its", "It's", "I've", "I'm", "I'd", "We'll", "We're", "Here's", "That's", "It's", "A", "I", "If", "So", "Or", "In", "On", "At", "To", "Of", "As", "By", "An", "It", "We", "My", "Do", "Did", "Is", "Are", "Was", "Be"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def content_numbers(text: str) -> set[str]:
    return set(CONTENT_NUMBER_RE.findall(text or ""))


def content_entities(text: str) -> set[str]:
    starts = {match.group(1) for match in SENTENCE_START_RE.finditer(text or "")}
    found = set()
    for match in ENTITY_RE.finditer(text or ""):
        parts = [part for part in match.group(0).split() if part not in starts and part not in STOP_CAPS]
        if not parts:
            continue
        if len(parts) == 1 and parts[0].isalpha() and parts[0][0].isupper() and parts[0][1:].islower() and len(parts[0]) < 4:
            continue
        found.add(" ".join(parts))
    return found


def reasons(row: dict) -> list[str]:
    found = []
    ratio = row["word_ratio"]
    if ratio < 0.67 or ratio > 1.5:
        found.append("length_hard")
    elif ratio < 0.8 or ratio > 1.25:
        found.append("length_band")
    numbers = row["authentic_number_count"]
    score = row["numeric_jaccard"] or 0
    if numbers >= 3 and score < 0.5:
        found.append("numbers_hard")
    elif numbers >= 2 and score < 0.75:
        found.append("numbers_soft")
    if row["shared_run"] >= 18:
        found.append("too_similar_hard")
    elif row["shared_run"] > 10:
        found.append("too_similar")
    elif row["shared_run"] < 1:
        found.append("no_shared_words")
    if not row["rewrite_sentence_final"]:
        found.append("rewrite_not_sentence_final")
    if row["authentic_entity_count"] >= 3 and (row["entity_jaccard"] or 0) < 0.5:
        found.append("entities_heuristic")
    if abs(row["negation_diff"]) > 2:
        found.append("negation")
    if abs(row["paragraphs_authentic"] - row["paragraphs_rewrite"]) > 2:
        found.append("paragraphs")
    return found


def score_text(authentic: str, rewrite: str, words: int) -> dict:
    numbers_a = set(NUMBER_RE.findall(authentic))
    numbers_b = set(NUMBER_RE.findall(rewrite))
    entities_a = {match.group(0) for match in ENTITY_RE.finditer(authentic)}
    entities_b = {match.group(0) for match in ENTITY_RE.finditer(rewrite)}
    item = {
        "authentic_words": words,
        "word_ratio": round(len(rewrite.split()) / max(1, words), 4),
        "numeric_jaccard": jaccard(numbers_a, numbers_b),
        "authentic_number_count": len(numbers_a),
        "entity_jaccard": jaccard(entities_a, entities_b),
        "authentic_entity_count": len(entities_a),
        "shared_run": shared_run(authentic, rewrite),
        "negation_diff": 0,
        "authentic_sentence_final": sentence_final(authentic),
        "rewrite_sentence_final": sentence_final(rewrite),
    }
    from verify_pairs import NEGATION_RE
    item["negation_diff"] = len(NEGATION_RE.findall(rewrite)) - len(NEGATION_RE.findall(authentic))
    item["label"] = classify(item)
    return item


def main() -> None:
    final = read_jsonl(EXP / "CONTRASTIVE_PAIR_CANDIDATES.jsonl")
    attempts = defaultdict(dict)
    for row in read_jsonl(EXP / "raw/rewrites.jsonl"):
        attempts[row["pair_id"]][row["attempt"]] = row
    passages = {row["pair_id"]: row for row in read_jsonl(EXP / "raw/passages.jsonl")}
    before = Counter()
    after = Counter()
    changed = Counter()
    for row in final:
        pair = passages[row["pair_id"]]
        first = score_text(pair["text"], attempts[row["pair_id"]][1]["rewrite"], pair["passage_words"])
        before[first["label"]] += 1
        after[row["label"]] += 1
        if 2 in attempts[row["pair_id"]]:
            changed[f"{first['label']}->{row['label']}"] += 1
    detail = []
    for row in final:
        content_a = content_numbers(row["authentic_text"])
        content_b = content_numbers(row["rewrite_text"])
        names_a = content_entities(row["authentic_text"])
        names_b = content_entities(row["rewrite_text"])
        failed = reasons(row)
        detail.append({
            "pair_id": row["pair_id"],
            "medium": row["medium"],
            "partition": row["partition"],
            "label": row["label"],
            "attempt": row.get("attempt") or row.get("rewrite_attempt"),
            "reasons": failed,
            "word_ratio": row["word_ratio"],
            "shared_run": row["shared_run"],
            "numeric_jaccard": row["numeric_jaccard"],
            "dropped_content_numbers": sorted(content_a - content_b),
            "added_content_numbers": sorted(content_b - content_a),
            "dropped_names": sorted(names_a - names_b)[:12],
            "added_names": sorted(names_b - names_a)[:12],
            "entity_jaccard": row["entity_jaccard"],
            "paragraph_gap": abs(row["paragraphs_authentic"] - row["paragraphs_rewrite"]),
        })
    by_medium = {}
    for medium in ("blog", "linkedin", "x"):
        subset = [row for row in detail if row["medium"] == medium]
        by_medium[medium] = dict(Counter(row["label"] for row in subset))
    reason_counts = Counter(reason for row in detail if row["label"] != "SUITABLE_CANDIDATE" for reason in row["reasons"])
    multi = Counter()
    for row in detail:
        if row["label"] == "SUITABLE_CANDIDATE":
            continue
        hard = [reason for reason in row["reasons"] if reason not in {"entities_heuristic", "paragraphs"}]
        multi[len(row["reasons"])] += 1
        row["hard_reasons"] = hard
    report = {
        "before_repair": dict(before),
        "after_repair": dict(after),
        "repairs": sum(changed.values()),
        "repair_transitions": dict(changed),
        "by_medium": by_medium,
        "reason_counts_on_non_suitable": dict(reason_counts),
        "reason_count_distribution": dict(multi),
        "rows": detail,
    }
    (EXP / "metrics/rejection_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
