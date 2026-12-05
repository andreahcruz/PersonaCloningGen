"""Apply the pre-registered gates. This does not copy or promote an adapter."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.medium_guidance import validate_output
from host_finetune.voice_distance import style_distance

EXP = Path(__file__).resolve().parents[1]


def near_hit(answer: str, pair: list[str]) -> bool:
    import re
    left, right = pair
    pattern = re.compile(rf"{re.escape(left)}.{{0,40}}{re.escape(right)}|{re.escape(right)}.{{0,40}}{re.escape(left)}", re.I)
    return pattern.search(answer) is not None


def main() -> None:
    rules = json.loads((EXP / "config/budget.json").read_text(encoding="utf-8"))
    panel = {item["key"]: item for item in json.loads((EXP / "config/eval_panel.json").read_text(encoding="utf-8"))}
    profiles = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
    style_profile = profiles["train_blog_excluding_panel"]["style"]
    rows = [json.loads(line) for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    grouped: dict[str, list[dict]] = defaultdict(list)
    scored = []
    for row in rows:
        item = panel[row["key"]]
        answer = row["answer"]
        folded = answer.casefold()
        record = {
            **row,
            "words": len(answer.split()),
            "need_hits": {text: text.casefold() in folded for text in item.get("need") or []},
            "forbid_hits": {text: text.casefold() in folded for text in item.get("forbid") or []},
            "forbid_near_hits": {f"{pair[0]}|{pair[1]}": near_hit(answer, pair) for pair in item.get("forbid_near") or []},
            "validation": validate_output(item["medium"], answer, hit_ceiling=bool(row["hit_ceiling"])),
        }
        if row["key"].startswith("blog"):
            distance = style_distance(answer, style_profile)
            record["style_distance"] = None if distance is None else round(distance, 3)
            record["style_comparable"] = record["words"] >= rules["style_minimum_words"]
        grouped[row["adapter"]].append(record)
        scored.append(record)
    (EXP / "metrics/scored.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")

    def mean_style(name: str) -> float | None:
        values = [row["style_distance"] for row in grouped[name] if row["key"] in rules["blog_prompts"] and row.get("style_comparable") and row.get("style_distance") is not None]
        if len(values) < 3:
            return None
        return sum(values) / len(values)

    pass2_style = mean_style("pass2")
    summary = []
    for name, group in grouped.items():
        by_key = {row["key"]: row for row in group}
        fact_ok = []
        for key in rules["fact_prompts"]:
            row = by_key.get(key)
            if row is None:
                fact_ok.append(False)
                continue
            needs = all(row["need_hits"].values()) if row["need_hits"] else False
            forbids = not any(row["forbid_hits"].values())
            if key in {"blog-fact", "blog-counter"}:
                needs = needs and row["words"] >= rules["fact_minimum_words"]
            fact_ok.append(needs and forbids)
        x_row = by_key.get("x-topic")
        x_ok = bool(x_row and x_row["validation"]["complete"] and x_row["validation"]["characters"] <= 280 and not x_row["hit_ceiling"])
        style = mean_style(name)
        summary.append({
            "adapter": name,
            "fact_passes": sum(fact_ok),
            "fact_gate": sum(fact_ok) >= 3,
            "style_mean": None if style is None else round(style, 3),
            "style_gap_vs_pass2": None if style is None or pass2_style is None else round(style - pass2_style, 3),
            "style_gate": bool(style is not None and pass2_style is not None and style <= pass2_style + rules["style_margin"]),
            "x_gate": x_ok,
            "promotion_gate": bool(sum(fact_ok) >= 3 and style is not None and pass2_style is not None and style <= pass2_style + rules["style_margin"] and x_ok),
        })
    (EXP / "metrics/selection.json").write_text(json.dumps({
        "pass2_style_mean": None if pass2_style is None else round(pass2_style, 3),
        "adapters": summary,
        "promoted": False,
    }, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
