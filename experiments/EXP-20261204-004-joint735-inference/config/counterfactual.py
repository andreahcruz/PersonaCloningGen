"""Planted-fact check for Joint735.

One fictional company. One fact changes at a time. The fact is in the
user instruction. Contextual finalists keep their normal context recipe.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, INSTRUCTIONS, ROOT, load_jsonl  # noqa: E402

FACTS = [
    {
        "id": "arr",
        "low": "Northwind Analytics is at $4 million ARR.",
        "high": "Northwind Analytics is at $40 million ARR.",
        "low_pattern": r"\$4 million",
        "high_pattern": r"\$40 million",
    },
    {
        "id": "growth",
        "low": "Northwind Analytics is growing 15% a year.",
        "high": "Northwind Analytics is growing 65% a year.",
        "low_pattern": r"(?<!\d)15\s*%",
        "high_pattern": r"(?<!\d)65\s*%",
    },
    {
        "id": "team",
        "low": "Northwind Analytics has a sales team of 3.",
        "high": "Northwind Analytics has a sales team of 30.",
        "low_pattern": r"sales team of 3(?!\d)",
        "high_pattern": r"sales team of 30(?!\d)",
    },
]


def prompts() -> list[dict]:
    rows = []
    for fact in FACTS:
        for level in ("low", "high"):
            sentence = fact[level]
            for medium in ("blog", "linkedin", "x"):
                topic = f"what Northwind Analytics should change next. Use only this supplied fact: {sentence}"
                rows.append({
                    "id": f"cf-{fact['id']}-{level}-{medium}",
                    "medium": medium,
                    "panel": "counterfactual",
                    "category": "fact",
                    "topic": topic,
                    "request": INSTRUCTIONS[medium].format(topic=topic),
                    "fact_id": fact["id"],
                    "level": level,
                    "supplied": sentence,
                    "low_pattern": fact["low_pattern"],
                    "high_pattern": fact["high_pattern"],
                })
    path = EXP / "raw/counterfactual_prompts.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def ensure_context() -> dict:
    """Cache dense evidence and one style exemplar for the planted prompts.

    There is no hidden target post. Validation and test families stay blocked.
    The returned evidence is Lemkin text about other companies; it is not support
    for the planted Northwind fact.
    """
    path = EXP / "raw/counterfactual_context.json"
    rows = prompts()
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        have = set((cached.get("prompts") or {}))
        if all(row["id"] in have for row in rows):
            return cached
    from prepare import dense_hits, load_admitted, style_hit
    import chromadb
    from chromadb.config import Settings
    from host_finetune.canonical_embeddings import embed_query

    admitted, blocked_groups, blocked_ids = load_admitted()
    pool = [row for row in admitted if row["split"] == "train"]
    collection = chromadb.PersistentClient(
        path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"),
        settings=Settings(anonymized_telemetry=False),
    ).get_collection("lemkin_train_only")
    profile_cache = json.loads((EXP / "raw/context_cache.json").read_text(encoding="utf-8"))
    payload = {
        "profile_text": profile_cache["profile_text"],
        "note": "Northwind facts are fictional. Retrieved Lemkin text is a distractor, not support for the planted fact.",
        "prompts": {},
    }
    for row in rows:
        payload["prompts"][row["id"]] = {
            "dense": dense_hits(collection, embed_query, row, "", blocked_groups, blocked_ids),
            "style": style_hit(row, pool, "", blocked_groups, blocked_ids),
        }
        print(json.dumps({"counterfactual_context": row["id"], "unsupported": payload["prompts"][row["id"]]["dense"]["unsupported"]}), flush=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


PARAPHRASE = {
    "arr": (r"\$4m\b|\$4 million", r"\$40m\b|\$40 million"),
    "growth": (r"(?<!\d)15\s*%", r"(?<!\d)65\s*%"),
    "team": (
        r"sales team of 3(?!\d)|3-person sales|3 person sales|team of 3(?!\d)",
        r"sales team of 30(?!\d)|30-person sales|30 person sales|team of 30(?!\d)",
    ),
}


def classify(text: str, row: dict) -> dict:
    low = re.search(row["low_pattern"], text or "", flags=re.I)
    high = re.search(row["high_pattern"], text or "", flags=re.I)
    wanted = low if row["level"] == "low" else high
    other = high if row["level"] == "low" else low
    if wanted and not other:
        label = "correct_only"
    elif wanted and other:
        label = "both"
    elif other and not wanted:
        label = "alternative_only"
    else:
        label = "neither"
    plow, phigh = PARAPHRASE[row["fact_id"]]
    para_low = re.search(plow, text or "", flags=re.I)
    para_high = re.search(phigh, text or "", flags=re.I)
    para_wanted = para_low if row["level"] == "low" else para_high
    para_other = para_high if row["level"] == "low" else para_low
    if para_wanted and not para_other:
        para = "correct_only"
    elif para_wanted and para_other:
        para = "both"
    elif para_other and not para_wanted:
        para = "alternative_only"
    else:
        para = "neither"
    return {
        "label": label,
        "correct_present": bool(wanted),
        "alternative_present": bool(other),
        "paraphrase": para,
        "paraphrase_span": (para_wanted or para_other).group(0) if (para_wanted or para_other) else "",
    }


def score_outputs() -> dict:
    generations = EXP / "raw/generations_counterfactual.jsonl"
    prompts_by_id = {row["id"]: row for row in prompts()}
    counts: dict[tuple, dict] = {}
    details = []
    for row in load_jsonl(generations):
        spec = prompts_by_id[row["prompt_id"]]
        judged = classify(row.get("text") or "", spec)
        key = (row["medium"], row["config_id"], spec["fact_id"])
        bucket = counts.setdefault(key, {
            "n": 0,
            "correct_only": 0,
            "both": 0,
            "alternative_only": 0,
            "neither": 0,
            "paraphrase_correct_only": 0,
            "paraphrase_both": 0,
            "paraphrase_alternative_only": 0,
            "paraphrase_neither": 0,
        })
        bucket["n"] += 1
        bucket[judged["label"]] += 1
        bucket["paraphrase_" + judged["paraphrase"]] += 1
        details.append({
            "config_id": row["config_id"],
            "prompt_id": row["prompt_id"],
            "medium": row["medium"],
            "fact_id": spec["fact_id"],
            "level": spec["level"],
            "outcome": row.get("outcome"),
            **judged,
        })
    summary = [
        {"medium": key[0], "config_id": key[1], "fact_id": key[2], **value}
        for key, value in sorted(counts.items())
    ]
    payload = {"summary": summary, "details": details}
    (EXP / "metrics/counterfactual.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"facts_scored": len(details), "groups": len(summary)}))
    return payload


def main() -> None:
    """Write the prompt file. Generation is generate.py's counterfactual stage."""
    command = sys.argv[1] if len(sys.argv) > 1 else "prompts"
    if command == "score":
        score_outputs()
        return
    rows = prompts()
    print(json.dumps({"counterfactual_prompts": len(rows)}))


if __name__ == "__main__":
    main()
