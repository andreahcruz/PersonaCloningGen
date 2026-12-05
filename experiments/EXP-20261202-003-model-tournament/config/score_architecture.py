"""Score architecture generations with completion-assessment.v2.

Does not replace CHECKPOINT_TOURNAMENT_RESULTS.csv or historical evaluations.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess
from host_finetune.voice_distance import style_distance

PROFILES = json.loads(
    (ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8")
)
STYLE = {
    "blog": PROFILES["train_blog_excluding_panel"]["style"],
    "x": PROFILES["train_x"]["style"],
    "linkedin": PROFILES["train_linkedin"]["style"],
}
WORD = re.compile(r"[A-Za-z0-9']+")
ARM_LABEL = {
    "A": "fine-tuning only",
    "B": "medium guidance",
    "C": "style example",
    "D": "dense retrieval",
    "E": "LightRAG",
    "F": "PersonaRAG rewrite and rerank",
    "G": "guidance plus dense",
    "H": "dense plus LightRAG",
    "I": "guidance, style example, dense, and LightRAG",
}


def windows(text: str, size: int = 8) -> set[str]:
    words = [word.casefold() for word in WORD.findall(text or "")]
    if len(words) < size:
        return set()
    return {" ".join(words[index:index + size]) for index in range(len(words) - size + 1)}


def topic_hit(text: str, groups: list[list[str]]) -> bool:
    folded = (text or "").casefold()
    return all(any(term.casefold() in folded for term in group) for group in groups)


def repetition_ratio(text: str) -> float:
    words = [word.casefold() for word in WORD.findall(text or "")]
    if len(words) < 12:
        return 0.0
    spans = [" ".join(words[index:index + 4]) for index in range(len(words) - 3)]
    counts = Counter(spans)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return round(repeated / len(spans), 4)


def main() -> None:
    if EVALUATOR_VERSION != "completion-assessment.v2":
        raise SystemExit("scorer is not v2")
    panel = {
        row["key"]: row
        for row in json.loads((EXP / "DEVELOPMENT_EVALUATION_PANEL.json").read_text(encoding="utf-8"))["requests"]
    }
    rows = []
    for line in (EXP / "raw/architecture_generations.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    scored = []
    for row in rows:
        if "answer" not in row:
            continue
        medium = row["medium"]
        answer = row.get("answer") or ""
        result = assess(medium, answer, stop_reason=row.get("stop_reason") or "other", hit_ceiling=bool(row.get("hit_ceiling")))
        distance = style_distance(answer, STYLE.get(medium))
        limit = CHAR_LIMITS.get(medium)
        retrieved = row.get("retrieved") or {}
        copied = {}
        answer_windows = windows(answer)
        for label, text in retrieved.items():
            source = windows(text or "")
            overlap = answer_windows & source
            copied[label] = len(overlap)
        groups = panel.get(row["key"], {}).get("topic_groups") or []
        scored.append({
            "adapter": row["adapter"],
            "arm": row["arm"],
            "arm_label": ARM_LABEL.get(row["arm"], row["arm"]),
            "key": row["key"],
            "medium": medium,
            "seed": row["seed"],
            "finished": result["finished"],
            "reason": result["reason"],
            "natural_eos": result["natural_eos"],
            "words": result["words"],
            "characters": result["characters"],
            "platform_ok": True if limit is None else result["characters"] <= limit,
            "style": None if distance is None else round(distance, 3),
            "topic_hit": topic_hit(answer, groups),
            "repetition": repetition_ratio(answer),
            "prompt_tokens": row.get("prompt_tokens"),
            "output_budget": row.get("output_budget"),
            "tokens": row.get("tokens"),
            "stop_reason": row.get("stop_reason"),
            "hit_ceiling": row.get("hit_ceiling"),
            "omitted": json.dumps(row.get("omitted") or []),
            "included": json.dumps(row.get("included") or {}),
            "reused_from": row.get("reused_from") or "",
            "dense_copy_windows": copied.get("dense", 0),
            "personarag_copy_windows": copied.get("personarag", 0),
            "lightrag_copy_windows": copied.get("lightrag", 0),
            "evaluator": EVALUATOR_VERSION,
        })
    destination = EXP / "MODEL_ARCHITECTURE_INTERACTION_RESULTS.csv"
    fields = list(scored[0].keys()) if scored else ["adapter"]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(scored)
    print(json.dumps({"rows": len(scored), "evaluator": EVALUATOR_VERSION}))
    for row in scored:
        print(json.dumps({
            "adapter": row["adapter"], "arm": row["arm"], "key": row["key"],
            "finished": row["finished"], "platform_ok": row["platform_ok"],
            "topic_hit": row["topic_hit"], "style": row["style"],
            "words": row["words"], "characters": row["characters"],
            "reason": row["reason"], "copy": row["dense_copy_windows"] + row["personarag_copy_windows"] + row["lightrag_copy_windows"],
        }))


if __name__ == "__main__":
    main()
