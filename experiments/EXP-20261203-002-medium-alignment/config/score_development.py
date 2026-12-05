"""Score development generations. Does not read the DEC-049 ledger."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
LEDGER = EXP / "raw/development_generations.jsonl"


def load() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values: list[float]) -> str:
    if not values:
        return ""
    return f"{sum(values) / len(values):.4f}"


def write_specialist(rows: list[dict]) -> None:
    grouped = defaultdict(list)
    for row in rows:
        if row["panel"] != "panel":
            continue
        grouped[(row["adapter"], row["medium"])].append(row)
    path = EXP / "SPECIALIST_COMPARISON_RESULTS.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "adapter", "medium", "n", "finished", "platform_ok", "style_mean", "characters_mean", "evidence_class",
        ])
        writer.writeheader()
        for (adapter, medium), items in sorted(grouped.items()):
            writer.writerow({
                "adapter": adapter,
                "medium": medium,
                "n": len(items),
                "finished": sum(bool(item["finished"]) for item in items),
                "platform_ok": sum(bool(item["platform_ok"]) for item in items),
                "style_mean": mean([item["style_distance"] for item in items if item.get("style_distance") is not None]),
                "characters_mean": mean([item["characters"] for item in items]),
                "evidence_class": "development",
            })


def write_matched(rows: list[dict]) -> None:
    grouped = defaultdict(list)
    for row in rows:
        if row["panel"] not in {"panel", "panel-context"} or row["medium"] != "blog":
            continue
        if "context-free" not in row["adapter"] and "context-aware" not in row["adapter"]:
            continue
        grouped[(row["adapter"], row["panel"])].append(row)
    path = EXP / "MATCHED_CONTEXT_ALIGNMENT_RESULTS.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "model", "inference_context", "medium", "n", "finished", "style_mean", "required_fact_hits", "status",
        ])
        writer.writeheader()
        if not grouped:
            writer.writerow({
                "model": "pending", "inference_context": "", "medium": "", "n": "",
                "finished": "", "style_mean": "", "required_fact_hits": "", "status": "not_generated",
            })
            return
        for (adapter, panel), items in sorted(grouped.items()):
            writer.writerow({
                "model": adapter,
                "inference_context": "rendered_medium_guidance" if panel == "panel-context" else "none",
                "medium": "blog",
                "n": len(items),
                "finished": sum(bool(item["finished"]) for item in items),
                "style_mean": mean([item["style_distance"] for item in items if item.get("style_distance") is not None]),
                "required_fact_hits": "",
                "status": "development_optional_context",
            })


MULTIPLIERS = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "million": 1e6,
    "b": 1e9, "bn": 1e9, "billion": 1e9,
}
AMOUNT_EXPRESSION = re.compile(
    r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(k|m|b|bn|thousand|million|billion)?\b",
    re.I,
)


def amount_values(text: str) -> list[float]:
    found = []
    for match in AMOUNT_EXPRESSION.finditer(text or ""):
        number = float(match.group(1).replace(",", ""))
        unit = (match.group(2) or "").casefold()
        found.append(number * MULTIPLIERS.get(unit, 1.0))
    return found


def same_value(left: float, right: float) -> bool:
    scale = max(abs(left), abs(right), 1.0)
    return abs(left - right) / scale < 1e-6


def amount_in(text: str, amount: str) -> bool:
    targets = amount_values(amount)
    if not targets:
        return False
    return any(same_value(target, found) for target in targets for found in amount_values(text))


def fact_row(text: str, required: list[str], forbidden: list[str]) -> dict:
    present = [item for item in required if amount_in(text, item)]
    blocked = [item for item in forbidden if amount_in(text, item)]
    return {"present": len(present), "required": len(required), "forbidden": len(blocked)}


def write_grounding(rows: list[dict]) -> None:
    grouped = defaultdict(list)
    for row in rows:
        if row["panel"] not in {"grounding", "grounding-schema"}:
            continue
        grouped[(row["adapter"], row["panel"])].append(row)
    path = EXP / "GROUNDED_ARCHITECTURE_RESULTS.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "generator", "evidence", "n", "required_recall", "forbidden_intrusions", "status",
        ])
        writer.writeheader()
        if not grouped:
            writer.writerow({
                "generator": "pending", "evidence": "", "n": "", "required_recall": "",
                "forbidden_intrusions": "", "status": "not_generated",
            })
            return
        for (adapter, panel), items in sorted(grouped.items()):
            present = required = forbidden = 0
            for item in items:
                scored = fact_row(item["answer"], item.get("required_amounts") or [], item.get("forbidden_amounts") or [])
                present += scored["present"]
                required += scored["required"]
                forbidden += scored["forbidden"]
            writer.writerow({
                "generator": adapter,
                "evidence": "schema_required_facts" if panel == "grounding-schema" else "amount_in_user_prompt",
                "n": len(items),
                "required_recall": f"{present}/{required}",
                "forbidden_intrusions": forbidden,
                "status": "development_grounding",
            })


def main() -> None:
    rows = load()
    write_specialist(rows)
    write_matched(rows)
    write_grounding(rows)
    print(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
