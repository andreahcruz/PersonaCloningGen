"""Improved preference pairs from the executed coverage rows.

Chosen texts are authentic curriculum outputs. Rejected texts are controlled
corruptions or similar-length authentic posts from a different subject.
Development-screen drafts and reserved evaluation text are not used.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import bisect
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiments/EXP-20261202-001-writing-convergence"
ORDER = OLD / "audit/PROPOSED_INTERLEAVED_ORDER.csv"
CURRICULUM = OLD / "raw/coverage_curriculum.jsonl"
AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|b|million|billion)?", re.I)
CAPS = {
    "blog_unfinished": 120,
    "blog_repetitive": 80,
    "blog_topic_drift": 80,
    "opening_unfinished": 40,
    "x_overlong": 120,
    "x_topic_drift": 80,
    "linkedin_unfinished": 60,
    "linkedin_overlong": 60,
    "linkedin_topic_drift": 60,
    "figures_changed": 40,
}


def prompt_of(row: dict) -> str:
    return "\n".join(message.get("content") or "" for message in (row.get("messages") or []))


def words(text: str) -> list[str]:
    return (text or "").split()


def rank(row: dict) -> str:
    return hashlib.sha256(str(row.get("id")).encode()).hexdigest()


def unfinished(text: str) -> str:
    tokens = words(text)
    if len(tokens) < 40:
        return ""
    cut = max(12, int(len(tokens) * 0.35))
    return " ".join(tokens[:cut]).rstrip(".,;:") + " and"


def repetitive(text: str) -> str:
    tokens = words(text)
    if len(tokens) < 80:
        return ""
    chunk = tokens[:40]
    repeated: list[str] = []
    while len(repeated) < len(tokens):
        repeated.extend(chunk)
    return " ".join(repeated[: len(tokens)])


def x_overlong(text: str) -> str:
    if len(text) > 280 or len(words(text)) < 8:
        return ""
    repeated = text
    while len(repeated) <= 280:
        repeated += " " + text
        if len(repeated) > 4000:
            break
    return repeated if len(repeated) > 280 else ""


def linkedin_verbose(text: str) -> str:
    tokens = words(text)
    if len(tokens) < 60:
        return ""
    target = max(int(len(tokens) * 2.5), len(tokens) + 120)
    repeated = text
    while len(words(repeated)) < target and len(repeated) < 12000:
        repeated += "\n\n" + text
    return repeated if len(words(repeated)) >= len(tokens) * 2 else ""


def figures_changed(text: str) -> str:
    amounts = list(AMOUNT.finditer(text))
    if len(amounts) < 2:
        return ""

    def replace(match: re.Match) -> str:
        raw = match.group(0)
        return raw.replace("1", "7").replace("2", "9").replace("3", "8").replace("4", "6").replace("5", "3")

    changed = AMOUNT.sub(replace, text)
    return changed if changed != text else ""


def close_length(left: str, right: str) -> bool:
    a, b = len(words(left)), len(words(right))
    if a < 8 or b < 8:
        return False
    return abs(a - b) / max(a, b) <= 0.15


def take(pool: list[dict], used: set[str], predicate, corrupt, cap: int, made: list[dict]) -> None:
    for row in pool:
        if len([item for item in made if item["corruption"] == corrupt]) >= cap:
            return
        source = row.get("source_document_id") or row.get("id")
        if source in used:
            continue
        prompt = prompt_of(row)
        chosen = (row.get("output") or "").strip()
        rejected = predicate(row, prompt, chosen)
        if not rejected or rejected.strip() == chosen:
            continue
        made.append({
            "corruption": corrupt,
            "medium": row.get("medium"),
            "kind": row.get("kind"),
            "topic": row.get("topic"),
            "source_document_id": source,
            "group_id": row.get("group_id"),
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "chosen_words": len(words(chosen)),
            "rejected_words": len(words(rejected)),
            "prompt_has_supplied_figures": "supplied figures" in prompt.casefold(),
        })
        used.add(source)


def drift_factory(candidates: list[dict]):
    annotated = []
    for row in candidates:
        text = (row.get("output") or "").strip()
        annotated.append((len(words(text)), text, row))
    annotated.sort(key=lambda item: item[0])
    counts = [item[0] for item in annotated]

    def predicate(row: dict, prompt: str, chosen: str) -> str:
        count = len(words(chosen))
        lower = bisect.bisect_left(counts, int(count * 0.80))
        upper = bisect.bisect_right(counts, math.ceil(count * 1.20))
        best_text = ""
        best_gap = None
        for other_count, other_text, other in annotated[lower:upper]:
            if other is row or not other_text or other_text == chosen:
                continue
            if other.get("source_document_id") == row.get("source_document_id"):
                continue
            if other.get("group_id") and other.get("group_id") == row.get("group_id"):
                continue
            left_topic = row.get("topic") or ""
            right_topic = other.get("topic") or ""
            if left_topic and right_topic and left_topic == right_topic:
                continue
            if prompt_of(other) == prompt:
                continue
            gap = abs(other_count - count) / max(other_count, count)
            if gap <= 0.15 and (best_gap is None or gap < best_gap):
                best_text = other_text
                best_gap = gap
        return best_text

    return predicate


def interleave(pairs: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    for pair in pairs:
        buckets[pair["corruption"]].append(pair)
    totals = {name: len(rows) for name, rows in buckets.items()}
    target = sum(totals.values())
    seen = Counter()
    ordered = []
    recent = []
    while len(ordered) < target:
        progress = len(ordered) + 1
        best_name = None
        best_score = None
        for name, rows in buckets.items():
            if not rows:
                continue
            score = totals[name] * progress / target - seen[name]
            if recent and name == recent[-1]:
                score -= 0.35
            if best_score is None or score > best_score:
                best_score = score
                best_name = name
        chosen = buckets[best_name].pop(0)
        if recent and chosen["medium"] == ordered[-1]["medium"]:
            swap = next((index for index, item in enumerate(buckets[best_name][:8]) if item["medium"] != ordered[-1]["medium"]), None)
            if swap is not None:
                buckets[best_name].insert(0, chosen)
                chosen = buckets[best_name].pop(swap + 1)
        ordered.append(chosen)
        seen[best_name] += 1
        recent.append(best_name)
    return ordered


def main() -> None:
    allowed = set()
    with ORDER.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            allowed.add(row["row_id"])
    rows = []
    with CURRICULUM.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id") in allowed:
                rows.append(row)
    for pool in (rows,):
        pool.sort(key=rank)
    blogs = [row for row in rows if row.get("medium") == "blog" and row.get("kind") == "persona"]
    openings = [row for row in rows if row.get("medium") == "opening"]
    x_topic = [row for row in rows if row.get("medium") == "x" and row.get("kind") == "topic"]
    x_rows = x_topic + [row for row in rows if row.get("medium") == "x" and row.get("kind") != "topic"]
    li_topic = [row for row in rows if row.get("medium") == "linkedin" and row.get("kind") == "topic"]
    li_rows = li_topic + [row for row in rows if row.get("medium") == "linkedin" and row.get("kind") != "topic"]
    realized = [row for row in rows if row.get("kind") == "realization"]
    used: set[str] = set()
    made: list[dict] = []
    take(blogs, used, lambda row, prompt, chosen: unfinished(chosen), "blog_unfinished", CAPS["blog_unfinished"], made)
    take(blogs, used, lambda row, prompt, chosen: repetitive(chosen), "blog_repetitive", CAPS["blog_repetitive"], made)
    take(blogs, used, drift_factory(blogs), "blog_topic_drift", CAPS["blog_topic_drift"], made)
    take(openings, used, lambda row, prompt, chosen: unfinished(chosen), "opening_unfinished", CAPS["opening_unfinished"], made)
    take(x_rows, used, lambda row, prompt, chosen: x_overlong(chosen), "x_overlong", CAPS["x_overlong"], made)
    take(x_topic, used, drift_factory(x_topic), "x_topic_drift", CAPS["x_topic_drift"], made)
    take(li_rows, used, lambda row, prompt, chosen: unfinished(chosen), "linkedin_unfinished", CAPS["linkedin_unfinished"], made)
    take(li_rows, used, lambda row, prompt, chosen: linkedin_verbose(chosen), "linkedin_overlong", CAPS["linkedin_overlong"], made)
    take(li_topic, used, drift_factory(li_topic), "linkedin_topic_drift", CAPS["linkedin_topic_drift"], made)
    def figure_predicate(row: dict, prompt: str, chosen: str) -> str:
        if "supplied figures" not in prompt.casefold() or "$" not in prompt:
            return ""
        return figures_changed(chosen)
    take(realized, used, figure_predicate, "figures_changed", CAPS["figures_changed"], made)
    ordered = interleave(made)
    for index, pair in enumerate(ordered):
        pair["id"] = f"ipref-{index:04d}"
    raw = EXP / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / "preference_pairs.jsonl").open("w", encoding="utf-8") as handle:
        for pair in ordered:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    report = {
        "pairs": len(ordered),
        "caps": CAPS,
        "by_corruption": dict(Counter(pair["corruption"] for pair in ordered)),
        "by_medium": dict(Counter(pair["medium"] for pair in ordered)),
        "by_kind": dict(Counter(pair["kind"] for pair in ordered)),
        "topic_conditioned": sum(1 for pair in ordered if pair["kind"] == "topic"),
        "figures_prompts_marked": sum(1 for pair in ordered if pair["prompt_has_supplied_figures"]),
        "mean_chosen_words": round(sum(pair["chosen_words"] for pair in ordered) / max(1, len(ordered)), 1),
        "mean_rejected_words": round(sum(pair["rejected_words"] for pair in ordered) / max(1, len(ordered)), 1),
        "eligible_executed_rows": len(rows),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/preference_pairs.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
