"""Score the diagnostic generations with the overnight metrics.

Evidence-word overlap is lexical uptake, not factual grounding. Joint success
is a usability gate, not an authorship score. Style distance is a surface proxy.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261204-002-arch-search"
sys.path.insert(0, str(ROOT))

from host_finetune.completion_assessment import assess  # noqa: E402
from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS  # noqa: E402
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402
from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, reference_profile, style_distance  # noqa: E402

WORD = re.compile(r"[A-Za-z0-9'$%]+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has",
    "write", "post", "blog", "jason", "lemkin",
}
REFUSAL = ("i can't help", "i cannot help", "i can’t help")
NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?\s*(?:million|percent|people|%)?")


def words(text: str) -> set[str]:
    return {word.casefold() for word in WORD.findall(text or "") if len(word) > 3 and word.casefold() not in STOP}


def text_repeat(text: str) -> bool:
    tokens = [word.casefold() for word in WORD.findall(text or "")]
    counts: dict[tuple, int] = {}
    for index in range(len(tokens) - 7):
        gram = tuple(tokens[index:index + 8])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= 3:
            return True
    return False


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return None if not values else statistics.fmean(values)


def se(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    if len(values) < 2:
        return None
    return statistics.stdev(values) / math.sqrt(len(values))


def profiles() -> tuple[dict, dict]:
    admitted = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
    texts = {medium: [] for medium in ("blog", "linkedin", "x")}
    with admitted.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            medium = row.get("source")
            if row.get("split") == "train" and medium in texts and len(texts[medium]) < 300:
                body = (row.get("body") or "").strip()
                if body:
                    texts[medium].append(body)
    return (
        {medium: reference_profile(rows) for medium, rows in texts.items()},
        {medium: reference_profile(rows, PERSPECTIVE_FEATURE_NAMES) for medium, rows in texts.items()},
    )


def load_rows() -> list[dict]:
    rows = []
    for path in (EXP / "raw/reused.jsonl", EXP / "raw/generations.jsonl"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    prompts = {}
    for path in (PREV / "raw/eval_round1").glob("*.json"):
        for row in json.loads(path.read_text(encoding="utf-8")):
            prompts[(path.stem, row["id"])] = row
    for row in rows:
        if row.get("system"):
            continue
        prompt = prompts.get((row.get("prompt_config"), row.get("prompt_id")))
        if prompt is None:
            continue
        row["system"] = prompt.get("system") or ""
        row["evidence_texts"] = prompt.get("evidence_texts") or []
        row.setdefault("request", prompt.get("request"))
    return rows


def score_row(row: dict, style: dict, stance: dict) -> dict:
    text = row.get("text") or ""
    incomplete = row["outcome"] in {"token_cap", "repetition", "empty"}
    completion = assess(row["medium"], text, stop_reason="eos" if row["outcome"] == "eos" else "other", hit_ceiling=incomplete)
    limit = PLATFORM_CHAR_LIMITS.get(row["medium"])
    platform_ok = True if limit is None else completion["characters"] <= limit
    topic_hits = len(words(row.get("request") or "") & words(text))
    copy_span = longest_shared_word_span(text, row.get("system") or "")
    evidence = " ".join(row.get("evidence_texts") or [])
    refusal = any(phrase in text.casefold() for phrase in REFUSAL)
    return {
        **{key: row.get(key) for key in ("study", "condition", "recipe", "medium", "specialization", "adapter_id", "prompt_config", "prompt_id", "step", "fact", "value", "reused_from")},
        "outcome": row["outcome"],
        "eos": row["outcome"] == "eos",
        "token_cap": row["outcome"] == "token_cap",
        "label_repetition": row["outcome"] == "repetition",
        "text_repetition": text_repeat(text),
        "finished": bool(completion["substantive_complete"]),
        "platform_ok": platform_ok,
        "format_ok": platform_ok,
        "topic_hits": topic_hits,
        "copy_span": copy_span,
        "copy_fail": copy_span >= 8,
        "refusal": refusal,
        "evidence_word_hits": len(words(evidence) & words(text)) if evidence else 0,
        "style_distance": style_distance(text, style[row["medium"]]),
        "perspective_distance": style_distance(text, stance[row["medium"]]),
        "joint_success": bool(completion["substantive_complete"] and platform_ok and topic_hits >= 2 and copy_span < 8 and not refusal),
        "new_tokens": row["new_tokens"],
        "seconds": row["seconds"],
        "words": completion["words"],
        "characters": completion["characters"],
    }


def summarize(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "eos": sum(row["eos"] for row in rows),
        "token_cap": sum(row["token_cap"] for row in rows),
        "label_repetition": sum(row["label_repetition"] for row in rows),
        "text_repetition": sum(row["text_repetition"] for row in rows),
        "finished": sum(row["finished"] for row in rows),
        "format_ok": sum(row["format_ok"] for row in rows),
        "copy_fail": sum(row["copy_fail"] for row in rows),
        "refusal": sum(row["refusal"] for row in rows),
        "joint_success": sum(row["joint_success"] for row in rows),
        "style_distance": mean([row["style_distance"] for row in rows]),
        "perspective_distance": mean([row["perspective_distance"] for row in rows]),
        "evidence_word_hits": mean([row["evidence_word_hits"] for row in rows]),
        "new_tokens": mean([row["new_tokens"] for row in rows]),
        "seconds": mean([row["seconds"] for row in rows]),
        "topic_hits": mean([row["topic_hits"] for row in rows]),
    }


def paired(left: list[dict], right: list[dict], metric: str) -> dict:
    by_id = {row["prompt_id"]: row for row in right}
    deltas = []
    for row in left:
        other = by_id.get(row["prompt_id"])
        if other is None:
            continue
        deltas.append(float(row[metric]) - float(other[metric]))
    return {"n": len(deltas), "mean": mean(deltas), "se": se(deltas)}


def classify(cells: dict[str, dict]) -> str:
    """Conservative label. Five prompts cannot support a close call."""
    def joint(name: str) -> float:
        cell = cells[name]
        return cell["joint_success"] / cell["n"] if cell["n"] else 0
    ba = joint("B") - joint("A")
    db = joint("D") - joint("B")
    dc = joint("D") - joint("C")
    ca = joint("C") - joint("A")
    if ba <= -0.4 and dc <= -0.4:
        return "contextual information appears detrimental regardless of training"
    if db >= 0.4 and dc >= 0.2:
        return "context-aware SFT appears beneficial"
    if db <= -0.4:
        return "context-aware SFT appears detrimental"
    if ba >= 0.4 and abs(db) < 0.4 and ca > -0.4:
        return "inference-only conditioning appears sufficient"
    return "inconclusive"


def ablation_tables(scored: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in scored:
        if row["study"] != "ablation":
            continue
        grouped[(row["medium"], row["specialization"], row["recipe"], row["condition"])].append(row)
    tables = []
    for medium, spec, recipe in sorted({key[:3] for key in grouped}):
        cells = {condition: summarize(grouped[(medium, spec, recipe, condition)]) for condition in "ABCD"}
        if any(cells[condition]["n"] == 0 for condition in "ABCD"):
            continue
        contrasts = {}
        for metric in ("joint_success", "style_distance", "perspective_distance", "finished", "format_ok", "copy_fail", "text_repetition", "evidence_word_hits", "eos"):
            by_condition = {condition: grouped[(medium, spec, recipe, condition)] for condition in "ABCD"}
            contrasts[metric] = {
                "B-A": paired(by_condition["B"], by_condition["A"], metric),
                "D-B": paired(by_condition["D"], by_condition["B"], metric),
                "C-A": paired(by_condition["C"], by_condition["A"], metric),
                "D-C": paired(by_condition["D"], by_condition["C"], metric),
            }
            interaction = []
            b = {row["prompt_id"]: row for row in by_condition["B"]}
            c = {row["prompt_id"]: row for row in by_condition["C"]}
            d = {row["prompt_id"]: row for row in by_condition["D"]}
            for row in by_condition["A"]:
                if row["prompt_id"] in b and row["prompt_id"] in c and row["prompt_id"] in d:
                    interaction.append((float(d[row["prompt_id"]][metric]) - float(c[row["prompt_id"]][metric])) - (float(b[row["prompt_id"]][metric]) - float(row[metric])))
            contrasts[metric]["interaction"] = {"n": len(interaction), "mean": mean(interaction), "se": se(interaction)}
        tables.append({
            "medium": medium,
            "specialization": spec,
            "recipe": recipe,
            "cells": cells,
            "contrasts": contrasts,
            "classification_joint_success": classify(cells),
        })
    return tables


WORDS = {"3": "three", "30": "thirty", "4": "four", "40": "forty", "15": "fifteen", "65": "sixty-five"}


def contains_value(text: str, fact: str, value: str) -> bool:
    if fact == "arr":
        return re.search(rf"\$?\b{re.escape(value)}\s*million|\$?\b{re.escape(value)}m\b", text, re.I) is not None
    if fact == "growth":
        return re.search(rf"\b{re.escape(value)}\s*(?:percent|%)", text, re.I) is not None
    word = WORDS.get(value, value)
    return re.search(rf"\b(?:{re.escape(value)}|{re.escape(word)})\b", text, re.I) is not None and re.search(
        r"sales|team|people|salesperson", text, re.I
    ) is not None


def counterfactual(scored: list[dict]) -> list[dict]:
    rows = [row for row in scored if row["study"] == "counterfactual"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["adapter_id"], row["medium"], row["fact"], row["value"])].append(row)
    out = []
    for key, group in sorted(grouped.items()):
        adapter, medium, fact, value = key
        texts = []
        # The scored row does not keep the text. Rejoin below.
        out.append({"adapter_id": adapter, "medium": medium, "fact": fact, "value": value, "n": len(group)})
    return out


def main() -> None:
    style, stance = profiles()
    raw = load_rows()
    scored = [score_row(row, style, stance) for row in raw]
    (EXP / "raw/scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    tables = ablation_tables(scored)
    (EXP / "metrics/ablation_table.json").write_text(json.dumps(tables, indent=2), encoding="utf-8")
    matched = []
    grouped = defaultdict(list)
    for row in scored:
        if row["study"] == "matched_steps":
            grouped[(row["adapter_id"], row["medium"], row["step"])].append(row)
    for key, rows in sorted(grouped.items()):
        matched.append({"adapter_id": key[0], "medium": key[1], "step": key[2], **summarize(rows)})
    (EXP / "metrics/matched_steps.json").write_text(json.dumps(matched, indent=2), encoding="utf-8")
    by_text = {(row.get("adapter_id"), row.get("medium"), row.get("fact"), row.get("value")): row.get("text") or "" for row in raw if row.get("study") == "counterfactual"}
    facts = []
    for (adapter, medium, fact, value), text in sorted(by_text.items()):
        other_values = {"arr": ["4", "40"], "growth": ["15", "65"], "team": ["3", "30"]}[fact]
        held = [item for item in other_values if item != value]
        facts.append({
            "adapter_id": adapter,
            "medium": medium,
            "fact": fact,
            "value": value,
            "mentions_supplied": contains_value(text, fact, value),
            "mentions_alternate": any(contains_value(text, fact, item) for item in held),
            "numbers": NUMBER.findall(text)[:12],
            "words": len(text.split()),
            "text_repetition": text_repeat(text),
        })
    (EXP / "metrics/counterfactual.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    diagnostic_path = EXP / "raw/diagnostic_generations.jsonl"
    diagnostic = []
    if diagnostic_path.is_file():
        grouped_diag = defaultdict(list)
        for line in diagnostic_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = {}
            scored_row = score_row({
                **row,
                "study": "diagnostic_train",
                "recipe": row.get("condition"),
                "specialization": row["adapter_id"].split("__")[0],
                "prompt_config": row["adapter_id"],
                "system": "",
                "evidence_texts": [],
                "reused_from": None,
                "fact": None,
                "value": None,
            }, style, stance)
            grouped_diag[(row["adapter_id"], row["step"], row["medium"])].append(scored_row)
        for key, group in sorted(grouped_diag.items()):
            diagnostic.append({"adapter_id": key[0], "step": key[1], "medium": key[2], **summarize(group)})
        (EXP / "metrics/diagnostic_steps.json").write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
    print(json.dumps({"scored": len(scored), "ablation_rows": len(tables), "matched_rows": len(matched), "facts": len(facts), "diagnostic": len(diagnostic)}))


if __name__ == "__main__":
    main()
