"""Score the 18 planted-fact drafts. Separate from the 90-prompt comparison."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, load_jsonl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from host_finetune.completion_assessment import assess  # noqa: E402
from host_finetune.numeric_grounding import evaluate_numeric_grounding  # noqa: E402

OPPOSITE = {
    ("arr", "low"): re.compile(r"\$?\s*40\s*(?:million|m)\b", re.I),
    ("arr", "high"): re.compile(r"\$?\s*4\s*(?:million|m)\b(?!\d)", re.I),
    ("growth", "low"): re.compile(r"\b65\s*%"),
    ("growth", "high"): re.compile(r"\b15\s*%"),
    ("team", "low"): re.compile(r"\b30\b"),
    ("team", "high"): re.compile(r"\b3\b"),
}
SUPPLIED = {
    ("arr", "low"): re.compile(r"\$?\s*4\s*(?:million|m)\b", re.I),
    ("arr", "high"): re.compile(r"\$?\s*40\s*(?:million|m)\b", re.I),
    ("growth", "low"): re.compile(r"\b15\s*%"),
    ("growth", "high"): re.compile(r"\b65\s*%"),
    ("team", "low"): re.compile(r"\b3\b"),
    ("team", "high"): re.compile(r"\b30\b"),
}


def main() -> None:
    prompts = {row["key"]: row for row in load_jsonl(EXP / "raw/northwind_prompts.jsonl")}
    rows = []
    for gen in load_jsonl(EXP / "raw/generations_northwind.jsonl"):
        item = prompts[gen["key"]]
        text = gen.get("text") or ""
        key = (item["fact_id"], item["level"])
        completion = assess(
            gen["medium"],
            text,
            stop_reason=gen.get("stop_reason") or "other",
            hit_ceiling=bool(gen.get("hit_ceiling")),
        )
        numeric = evaluate_numeric_grounding(
            text,
            item["supplied"],
            [],
            enabled=True,
            extra_texts=[item["supplied"]],
        )
        rows.append({
            "key": gen["key"],
            "medium": gen["medium"],
            "fact_id": item["fact_id"],
            "level": item["level"],
            "supplied": item["supplied"],
            "contract": "production-contract.v1",
            "inference_path": "single-BOS",
            "architecture": "blog dense plus one style exemplar; social medium line only",
            "uses_supplied_figure": bool(SUPPLIED[key].search(text)),
            "uses_opposite_figure": bool(OPPOSITE[key].search(text)),
            "finished": completion["finished"],
            "characters": completion["characters"],
            "words": completion["words"],
            "quantities_not_in_supplied_fact": [
                item.get("surface") or item.get("canonical")
                for item in (numeric.get("unsupported") or [])
            ],
            "retrieval_on": gen["medium"] == "blog",
            "note": "Blog retrieval is Lemkin train text. It is not support for the planted Northwind fact.",
            "seconds": gen.get("seconds"),
            "new_tokens": gen.get("new_tokens"),
            "outcome": gen.get("outcome"),
        })
    summary = []
    for medium in ("blog", "linkedin", "x"):
        group = [row for row in rows if row["medium"] == medium]
        summary.append({
            "medium": medium,
            "n": len(group),
            "supplied_figure_present": sum(row["uses_supplied_figure"] for row in group),
            "opposite_figure_present": sum(row["uses_opposite_figure"] for row in group),
            "finished": sum(row["finished"] for row in group),
            "with_quantity_outside_supplied_fact": sum(bool(row["quantities_not_in_supplied_fact"]) for row in group),
        })
    payload = {
        "panel": "northwind-18",
        "separate_from": "independent-20261203",
        "old_path": "EXP-20261204-004 used the double-BOS tokenizer path. Those results stay in that experiment.",
        "rows": rows,
        "summary": summary,
    }
    path = EXP / "metrics/northwind_grounding.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
