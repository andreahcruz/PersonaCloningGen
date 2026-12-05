"""Score the proxy panel with the existing deterministic metrics.

Joint success is the existing three-part gate: finished, inside the platform
limit, and on the requested topic. It is reported beside its parts.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from host_finetune.completion_assessment import assess  # noqa: E402
from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS  # noqa: E402
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)

WORD = __import__("re").compile(r"[A-Za-z0-9']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has",
    "write", "post", "blog", "about", "jason", "lemkin",
}


def words(text: str) -> set[str]:
    return {word.casefold() for word in WORD.findall(text or "") if len(word) > 3 and word.casefold() not in STOP}


def repeated(text: str) -> int:
    tokens = [word.casefold() for word in WORD.findall(text or "")]
    if len(tokens) < 8:
        return 0
    counts = {}
    for index in range(len(tokens) - 7):
        gram = " ".join(tokens[index:index + 8])
        counts[gram] = counts.get(gram, 0) + 1
    return max(counts.values())


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    rank = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        average = (start + end) / 2 + 1
        for position in range(start, end + 1):
            rank[order[position]] = average
        start = end + 1
    return rank


def spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    rx, ry = ranks(left), ranks(right)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = sum((a - mx) ** 2 for a in rx) ** 0.5
    den_y = sum((b - my) ** 2 for b in ry) ** 0.5
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return statistics.fmean(values)


def main() -> None:
    generations = [json.loads(line) for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    sft = json.loads((EXP / "raw/proxy_sft.json").read_text(encoding="utf-8"))
    train = [row for row in sft if row["split_role"] == "train" and row.get("output")]
    prompts = {
        (row["request_id"], row["recipe"]): row
        for row in sft if row["split_role"] == "eval"
    }
    profiles = {}
    perspective = {}
    for medium in ("blog", "linkedin", "x"):
        texts = [row["output"] for row in train if row["medium"] == medium]
        profiles[medium] = reference_profile(texts)
        perspective[medium] = reference_profile(texts, PERSPECTIVE_FEATURE_NAMES)
    scored = []
    for row in generations:
        prompt = prompts[(row["request_id"], row["recipe"])]
        system = next((message["content"] for message in prompt["messages"] if message["role"] == "system"), "")
        request = next(message["content"] for message in prompt["messages"] if message["role"] == "user")
        text = row["text"]
        completion = assess(row["medium"], text, stop_reason="ceiling" if row["hit_ceiling"] else "eos", hit_ceiling=row["hit_ceiling"])
        limit = PLATFORM_CHAR_LIMITS.get(row["medium"])
        platform_ok = True if limit is None else completion["characters"] <= limit
        topic_hits = len(words(request) & words(text))
        topic_direct = topic_hits >= 2
        copy_span = longest_shared_word_span(text, system)
        copy_fail = copy_span >= 8
        evidence_hits = len(words(system) & words(text))
        style = style_distance(text, profiles[row["medium"]])
        stance = style_distance(text, perspective[row["medium"]])
        repetition = repeated(text)
        has_evidence = "Factual evidence" in system or "Graph propositions" in system
        joint = bool(completion["substantive_complete"] and platform_ok and topic_direct and not copy_fail)
        scored.append({
            **row,
            "finished": bool(completion["substantive_complete"]),
            "platform_ok": platform_ok,
            "topic_hits": topic_hits,
            "topic_direct": topic_direct,
            "copy_span": copy_span,
            "copy_fail": copy_fail,
            "evidence_word_hits": evidence_hits,
            "has_evidence": has_evidence,
            "style_distance": None if style is None else round(style, 4),
            "perspective_distance": None if stance is None else round(stance, 4),
            "repetition": repetition,
            "characters": completion["characters"],
            "words": completion["words"],
            "joint_success": joint,
            "request": request,
        })
    (EXP / "raw/scored_generations.jsonl").write_text("".join(json.dumps({key: value for key, value in row.items() if key != "text"}) + "\n" for row in scored), encoding="utf-8")
    grouped = defaultdict(list)
    for row in scored:
        grouped[(row["model"], row["state"], row["medium"], row["recipe"])].append(row)
    table = []
    for key, rows in sorted(grouped.items()):
        table.append({
            "model": key[0], "state": key[1], "medium": key[2], "recipe": key[3], "n": len(rows),
            "finished": sum(row["finished"] for row in rows),
            "platform_ok": sum(row["platform_ok"] for row in rows),
            "topic_direct": sum(row["topic_direct"] for row in rows),
            "copy_fail": sum(row["copy_fail"] for row in rows),
            "joint_success": sum(row["joint_success"] for row in rows),
            "style_distance": mean([row["style_distance"] for row in rows]),
            "perspective_distance": mean([row["perspective_distance"] for row in rows]),
            "evidence_word_hits": mean([row["evidence_word_hits"] for row in rows]),
            "repetition_max": max(row["repetition"] for row in rows),
            "hit_ceiling": sum(row["hit_ceiling"] for row in rows),
            "seconds_mean": mean([row["seconds"] for row in rows]),
            "new_tokens_mean": mean([row["new_tokens"] for row in rows]),
        })
    comparisons = []
    for model in ("1b", "3b"):
        for state in ("base", "sft"):
            for medium in ("blog", "linkedin", "x"):
                cells = [row for row in table if row["model"] == model and row["state"] == state and row["medium"] == medium]
                cells = sorted(cells, key=lambda row: row["recipe"])
                baseline = next(row for row in cells if row["recipe"] == "C0")
                for row in cells:
                    comparisons.append({
                        "model": model, "state": state, "medium": medium, "recipe": row["recipe"],
                        "joint_delta": row["joint_success"] - baseline["joint_success"],
                        "style_delta": None if row["style_distance"] is None or baseline["style_distance"] is None else round(row["style_distance"] - baseline["style_distance"], 4),
                        "perspective_delta": None if row["perspective_distance"] is None or baseline["perspective_distance"] is None else round(row["perspective_distance"] - baseline["perspective_distance"], 4),
                        "topic_delta": row["topic_direct"] - baseline["topic_direct"],
                        "evidence_delta": None if row["evidence_word_hits"] is None or baseline["evidence_word_hits"] is None else round(row["evidence_word_hits"] - baseline["evidence_word_hits"], 3),
                        "joint_success": row["joint_success"],
                        "style_distance": row["style_distance"],
                    })
    correlations = []
    for state in ("base", "sft"):
        for medium in ("blog", "linkedin", "x"):
            for metric in ("joint_success", "style_distance", "perspective_distance", "topic_direct", "evidence_word_hits"):
                one = [row[metric] for row in table if row["model"] == "1b" and row["state"] == state and row["medium"] == medium]
                three = [row[metric] for row in table if row["model"] == "3b" and row["state"] == state and row["medium"] == medium]
                recipes = [row["recipe"] for row in table if row["model"] == "1b" and row["state"] == state and row["medium"] == medium]
                direction = 1 if metric != "style_distance" and metric != "perspective_distance" else -1
                rho = None
                if None not in one and None not in three:
                    rho = spearman([direction * value for value in one], [direction * value for value in three])
                correlations.append({
                    "state": state,
                    "medium": medium,
                    "metric": metric,
                    "spearman": None if rho is None else round(rho, 3),
                    "recipes": recipes,
                })
    (EXP / "metrics/proxy_metric_table.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    (EXP / "metrics/proxy_deltas.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    (EXP / "metrics/proxy_spearman.json").write_text(json.dumps(correlations, indent=2), encoding="utf-8")
    samples = [row for row in scored if row["recipe"] in {"C0", "C4", "C5", "C6", "C7"} and row["kind"] == "fact"]
    (EXP / "raw/representative_samples.json").write_text(json.dumps([{
        "model": row["model"], "state": row["state"], "medium": row["medium"], "recipe": row["recipe"],
        "request_id": row["request_id"], "joint_success": row["joint_success"], "copy_fail": row["copy_fail"],
        "style_distance": row["style_distance"], "text": row["text"][:1200],
    } for row in samples], indent=2), encoding="utf-8")
    print(json.dumps({"scored": len(scored), "cells": len(table), "correlations": correlations}, indent=2))


if __name__ == "__main__":
    main()
