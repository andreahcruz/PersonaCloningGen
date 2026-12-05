"""Score round-1 generations and estimate matched component effects.

The component table uses only the complete factorial. It does not invent a
single quality score. Lower style and perspective distances are closer to the
training-post profile.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(ROOT))

from host_finetune.completion_assessment import assess  # noqa: E402
from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS  # noqa: E402
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402
from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, reference_profile, style_distance  # noqa: E402

WORD = __import__("re").compile(r"[A-Za-z0-9']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has",
    "write", "post", "blog", "jason", "lemkin",
}
REFUSAL = ("i can't help", "i cannot help", "i can’t help")


def words(text: str) -> set[str]:
    return {word.casefold() for word in WORD.findall(text or "") if len(word) > 3 and word.casefold() not in STOP}


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return None if not values else statistics.fmean(values)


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
    style = {medium: reference_profile(rows) for medium, rows in texts.items()}
    stance = {medium: reference_profile(rows, PERSPECTIVE_FEATURE_NAMES) for medium, rows in texts.items()}
    return style, stance


def main() -> None:
    generations_path = EXP / "raw/generations.jsonl"
    eval_dir = EXP / "raw/eval_round1"
    table_name = "round1_table.json"
    effects_name = "round1_effects.json"
    scored_name = "scored_generations.jsonl"
    if len(sys.argv) >= 4:
        generations_path = EXP / sys.argv[1]
        eval_dir = EXP / sys.argv[2]
        table_name = sys.argv[3]
        effects_name = table_name.replace("table", "effects")
        scored_name = table_name.replace("table.json", "scored.jsonl")
    style, stance = profiles()
    matrix = {row["id"]: row for row in json.loads((EXP / "config/matrix.json").read_text(encoding="utf-8"))}
    prompts = {}
    for path in eval_dir.glob("*.json"):
        for row in json.loads(path.read_text(encoding="utf-8")):
            prompts[(path.stem, row["id"])] = row
    scored = []
    for line in generations_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = prompts[(row["config_id"], row["prompt_id"])]
        text = row.get("text") or ""
        incomplete = row["outcome"] in {"token_cap", "repetition", "empty"}
        completion = assess(
            row["medium"],
            text,
            stop_reason="eos" if row["outcome"] == "eos" else "other",
            hit_ceiling=incomplete,
        )
        limit = PLATFORM_CHAR_LIMITS.get(row["medium"])
        platform_ok = True if limit is None else completion["characters"] <= limit
        topic_hits = len(words(prompt["request"]) & words(text))
        copy_span = longest_shared_word_span(text, prompt.get("system") or "")
        evidence = " ".join(prompt.get("evidence_texts") or [])
        refusal = any(phrase in text.casefold() for phrase in REFUSAL)
        joint = bool(completion["substantive_complete"] and platform_ok and topic_hits >= 2 and copy_span < 8 and not refusal)
        scored.append({
            "config_id": row["config_id"],
            "prompt_id": row["prompt_id"],
            "medium": row["medium"],
            "outcome": row["outcome"],
            "finished": bool(completion["substantive_complete"]),
            "platform_ok": platform_ok,
            "topic_hits": topic_hits,
            "copy_span": copy_span,
            "copy_fail": copy_span >= 8,
            "refusal": refusal,
            "evidence_word_hits": len(words(evidence) & words(text)) if evidence else 0,
            "style_distance": style_distance(text, style[row["medium"]]),
            "perspective_distance": style_distance(text, stance[row["medium"]]),
            "joint_success": joint,
            "new_tokens": row["new_tokens"],
            "prompt_tokens": row["prompt_tokens"],
            "seconds": row["seconds"],
            "words": completion["words"],
            "characters": completion["characters"],
        })
    (EXP / "raw" / scored_name).write_text(
        "".join(json.dumps(row) + "\n" for row in scored),
        encoding="utf-8",
    )
    grouped = defaultdict(list)
    for row in scored:
        grouped[(row["config_id"], row["medium"])].append(row)
    table = []
    for (config_id, medium), rows in sorted(grouped.items()):
        config = matrix[config_id]
        table.append({
            "config_id": config_id,
            "medium": medium,
            "specialization": config["specialization"],
            "retrieval": config["retrieval"],
            "profile": config["profile"],
            "style": config["style"],
            "format": config["format"],
            "n": len(rows),
            "finished": sum(row["finished"] for row in rows),
            "platform_ok": sum(row["platform_ok"] for row in rows),
            "joint_success": sum(row["joint_success"] for row in rows),
            "copy_fail": sum(row["copy_fail"] for row in rows),
            "refusal": sum(row["refusal"] for row in rows),
            "token_cap": sum(row["outcome"] == "token_cap" for row in rows),
            "eos": sum(row["outcome"] == "eos" for row in rows),
            "repetition": sum(row["outcome"] == "repetition" for row in rows),
            "style_distance": mean([row["style_distance"] for row in rows]),
            "perspective_distance": mean([row["perspective_distance"] for row in rows]),
            "evidence_word_hits": mean([row["evidence_word_hits"] for row in rows]),
            "seconds_mean": mean([row["seconds"] for row in rows]),
            "new_tokens_mean": mean([row["new_tokens"] for row in rows]),
        })
    (EXP / "metrics" / table_name).write_text(json.dumps(table, indent=2), encoding="utf-8")
    effects = component_effects(table)
    (EXP / "metrics" / effects_name).write_text(json.dumps(effects, indent=2), encoding="utf-8")
    print(json.dumps({"scored": len(scored), "cells": len(table)}, indent=2))


def component_effects(table: list[dict]) -> list[dict]:
    """Matched on/off differences. A cell is one config on one medium."""
    effects = []
    metrics = ("joint_success", "style_distance", "perspective_distance", "finished", "platform_ok", "copy_fail", "evidence_word_hits")
    for medium in ("blog", "linkedin", "x"):
        cells = [row for row in table if row["medium"] == medium]
        for factor in ("profile", "style", "format"):
            deltas = []
            for left in cells:
                if left[factor] is not True:
                    continue
                match = next((
                    right for right in cells
                    if right["specialization"] == left["specialization"]
                    and right["retrieval"] == left["retrieval"]
                    and right["profile"] == (False if factor == "profile" else left["profile"])
                    and right["style"] == (False if factor == "style" else left["style"])
                    and right["format"] == (False if factor == "format" else left["format"])
                ), None)
                if match is None:
                    continue
                deltas.append((left, match))
            effects.append(summarize(medium, factor, deltas, metrics))
        for name, left_value, right_value in (
            ("dense_vs_none", "dense", "none"),
            ("lightrag_vs_none", "lightrag", "none"),
            ("lightrag_vs_dense", "lightrag", "dense"),
        ):
            deltas = []
            for left in cells:
                if left["retrieval"] != left_value:
                    continue
                match = next((
                    right for right in cells
                    if right["retrieval"] == right_value
                    and right["specialization"] == left["specialization"]
                    and right["profile"] == left["profile"]
                    and right["style"] == left["style"]
                    and right["format"] == left["format"]
                ), None)
                if match is None:
                    continue
                deltas.append((left, match))
            effects.append(summarize(medium, name, deltas, metrics))
    return effects


def summarize(medium: str, factor: str, pairs: list[tuple[dict, dict]], metrics: tuple[str, ...]) -> dict:
    out = {"medium": medium, "contrast": factor, "pairs": len(pairs)}
    for metric in metrics:
        values = []
        for left, right in pairs:
            if left[metric] is None or right[metric] is None:
                continue
            values.append(left[metric] - right[metric])
        out[metric] = None if not values else round(statistics.fmean(values), 4)
    return out


if __name__ == "__main__":
    main()
