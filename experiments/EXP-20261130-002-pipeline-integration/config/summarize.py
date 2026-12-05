"""Aggregate scored integration rows. Does not generate."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def pack(items, runs):
    def lookup(key, field):
        return (runs.get(key) or {}).get(field) or 0

    return {
        "n": len(items),
        "full_style": round(mean([item["full_style"] for item in items]), 4),
        "fixed_200": round(mean([item["fixed_200_style"] for item in items]), 4),
        "fixed_400": round(mean([item["fixed_400_style"] for item in items]), 4),
        "perspective": round(mean([item["perspective"] for item in items]), 4),
        "topic": round(mean([item["topic_coverage"] for item in items]), 4),
        "repetition": round(mean([item["repetition"] for item in items]), 4),
        "words": round(mean([item["words"] for item in items]), 1),
        "prompt_tokens_min": min(item["prompt_tokens"] for item in items),
        "prompt_tokens_max": max(item["prompt_tokens"] for item in items),
        "generated_tokens_mean": round(mean([item["generated_tokens"] for item in items]), 1),
        "total_tokens_max": max(item["total_tokens"] for item in items),
        "eos": sum(item["stop_reason"] == "eos" for item in items),
        "length": sum(item["stop_reason"] == "length" for item in items),
        "incomplete": sum(bool(item["high_confidence_incomplete"]) for item in items),
        "continues": sum(bool(item["continues_excerpt"]) for item in items),
        "copied_8": sum(bool(item["copied_8_words"]) for item in items),
        "citations": sum(bool(item["citation_artifact"]) for item in items),
        "number_overlap": None if mean([item["number_overlap"] for item in items]) is None else round(mean([item["number_overlap"] for item in items]), 4),
        "nvidia_max": max(item["nvidia_used_mib"] or 0 for item in items),
        "allocated_max": max(item["peak_allocated_mib"] or 0 for item in items),
        "shared_max": max(lookup(item["key"], "shared_mib") for item in items),
        "dropped_hits": sum(lookup(item["key"], "dropped_hits") for item in items),
        "dropped_trailers": sum(lookup(item["key"], "dropped_trailers") for item in items),
    }


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "metrics/scored.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    run_rows = [json.loads(line) for line in (EXP / "raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    runs = {row.get("key"): row for row in run_rows}
    new = sum(1 for row in run_rows if row.get("answer") and not row.get("reused_from") and row.get("phase") in {"compatibility", "component", "combined"})
    reused = sum(1 for row in run_rows if row.get("reused_from"))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["phase"], row["condition"])].append(row)
    summary = {
        "new_generations": new,
        "reused_generations": reused,
        "conditions": {f"{phase}:{condition}": pack(items, runs) for (phase, condition), items in sorted(groups.items())},
    }
    by_title = defaultdict(dict)
    for row in rows:
        if row["condition"] in {"ft_only", "persona", "format", "dense", "lightrag", "combined"}:
            by_title[row["prompt_id"]][row["condition"]] = {
                "full_style": row["full_style"],
                "perspective": row["perspective"],
                "topic": row["topic_coverage"],
                "words": row["words"],
                "incomplete": row["high_confidence_incomplete"],
                "stop": row["stop_reason"],
                "copied_8": row["copied_8_words"],
                "citations": row["citation_artifact"],
                "continues": row["continues_excerpt"],
                "repetition": row["repetition"],
                "prompt_tokens": row["prompt_tokens"],
                "generated_tokens": row["generated_tokens"],
                "total_tokens": row["total_tokens"],
                "number_overlap": row["number_overlap"],
            }
    summary["by_title"] = by_title
    (EXP / "metrics/summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"new": new, "reused": reused, "groups": list(summary["conditions"])}, indent=2))


if __name__ == "__main__":
    main()
