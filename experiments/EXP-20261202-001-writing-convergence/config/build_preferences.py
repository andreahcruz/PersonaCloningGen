"""Preference pairs from authentic rows and controlled corruptions.

The prompt is identical for the chosen and rejected answers. Rejected answers
are unfinished, repetitive, over the X length, or factually altered. No
generated draft from the development screen is used.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[A-Za-z0-9']+")
AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|b|million|billion)?", re.I)
CAPS = {"blog_unfinished": 200, "blog_repetitive": 100, "x_overlong": 160, "linkedin_unfinished": 80, "figures_changed": 40}


def rows():
    with (EXP / "raw/coverage_curriculum.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def prompt_of(row: dict) -> str:
    messages = row.get("messages") or []
    return "\n".join(message.get("content") or "" for message in messages)


def unfinished(text: str) -> str:
    tokens = text.split()
    if len(tokens) < 40:
        return ""
    cut = max(12, int(len(tokens) * 0.35))
    return " ".join(tokens[:cut]).rstrip(".,;:") + " and"


def repetitive(text: str) -> str:
    tokens = text.split()
    if len(tokens) < 80:
        return ""
    chunk = " ".join(tokens[:30])
    return " ".join([chunk, chunk, chunk, " ".join(tokens[30:80])])


def overlong(text: str) -> str:
    if len(text) > 280 or len(text.split()) < 8:
        return ""
    repeated = text
    while len(repeated) <= 280:
        repeated += " " + text
        if len(repeated) > 2000:
            break
    return repeated if len(repeated) > 280 else ""


def figures_changed(text: str) -> str:
    amounts = list(AMOUNT.finditer(text))
    if len(amounts) < 2:
        return ""
    def replace(match: re.Match) -> str:
        raw = match.group(0)
        return raw.replace("1", "7").replace("2", "9").replace("3", "8").replace("4", "6").replace("5", "3")
    changed = AMOUNT.sub(replace, text)
    return changed if changed != text else ""


def main() -> None:
    rng = random.Random(29873)
    pool = list(rows())
    rng.shuffle(pool)
    made = Counter()
    pairs = []
    seen_prompts = set()
    for row in pool:
        if all(made[name] >= cap for name, cap in CAPS.items()):
            break
        prompt = prompt_of(row)
        chosen = (row.get("output") or "").strip()
        if not prompt or not chosen or row.get("source_document_id") in seen_prompts:
            continue
        kind = row.get("kind")
        medium = row.get("medium")
        candidate = None
        corruption = None
        if kind == "realization" and made["figures_changed"] < CAPS["figures_changed"]:
            candidate, corruption = figures_changed(chosen), "figures_changed"
        elif medium == "x" and kind in {"persona", "topic"} and made["x_overlong"] < CAPS["x_overlong"]:
            candidate, corruption = overlong(chosen), "x_overlong"
        elif medium == "linkedin" and kind in {"persona", "topic"} and made["linkedin_unfinished"] < CAPS["linkedin_unfinished"]:
            candidate, corruption = unfinished(chosen), "linkedin_unfinished"
        elif medium == "blog" and kind == "persona" and made["blog_unfinished"] < CAPS["blog_unfinished"]:
            candidate, corruption = unfinished(chosen), "blog_unfinished"
        elif medium == "blog" and kind == "persona" and made["blog_repetitive"] < CAPS["blog_repetitive"]:
            candidate, corruption = repetitive(chosen), "blog_repetitive"
        if not candidate or candidate == chosen:
            continue
        if len(WORD.findall(candidate)) < 8:
            continue
        pairs.append({
            "id": f"pref-{len(pairs):04d}",
            "corruption": corruption,
            "medium": medium,
            "kind": kind,
            "source_document_id": row.get("source_document_id"),
            "prompt": prompt,
            "chosen": chosen,
            "rejected": candidate,
        })
        made[corruption] += 1
        seen_prompts.add(row.get("source_document_id"))
    destination = EXP / "raw/preference_pairs.jsonl"
    with destination.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    report = {"pairs": len(pairs), "corruptions": dict(made)}
    (EXP / "metrics/preference_pairs.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
