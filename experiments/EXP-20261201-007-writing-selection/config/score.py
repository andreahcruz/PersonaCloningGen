"""Score complete-blog and architecture drafts. Does not promote an adapter."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from host_finetune.medium_guidance import validate_output
from host_finetune.voice_distance import style_distance
from rules import invented_figures

EXP = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json"


def repeat_share(text: str) -> float:
    words = (text or "").split()
    if len(words) < 40:
        return 0.0
    grams = [" ".join(words[index:index + 8]).casefold() for index in range(len(words) - 7)]
    return round(1 - (len(set(grams)) / len(grams)), 3)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def main() -> None:
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))
    style_profiles = {
        "blog": profiles["train_blog_excluding_panel"]["style"],
    }
    for key, medium in (("train_x", "x"), ("train_linkedin", "linkedin")):
        if key in profiles and "style" in profiles[key]:
            style_profiles[medium] = profiles[key]["style"]
    rows = [json.loads(line) for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        answer = row.get("answer") or ""
        validation = validate_output(row["medium"], answer, hit_ceiling=bool(row["hit_ceiling"]))
        distance = None
        profile = style_profiles.get(row["medium"])
        if profile:
            found = style_distance(answer, profile)
            distance = None if found is None else round(found, 3)
        completed = (
            row.get("stop_reason") == "eos"
            and validation["terminal_punctuation"]
            and not validation["dangling_ending"]
            and not row.get("hit_ceiling")
            and validation["words"] >= (120 if row["medium"] == "blog" else 8 if row["medium"] == "x" else 40)
            and (row["medium"] != "x" or validation["characters"] <= 280)
        )
        record = {
            "adapter": row["adapter"], "key": row["key"], "arm": row["arm"], "medium": row["medium"],
            "panel": row["panel"], "stop_reason": row["stop_reason"], "hit_ceiling": row["hit_ceiling"],
            "tokens": row["tokens"], "prompt_tokens": row["prompt_tokens"], "ceiling": row["ceiling"],
            "seconds": row["seconds"], "words": validation["words"], "characters": validation["characters"],
            "style_distance": distance, "completed": completed, "repeat_share": repeat_share(answer),
            "invented_figures": invented_figures(row.get("instruction") or "", answer),
            "included": row.get("included"), "omitted": row.get("omitted"),
        }
        scored.append(record)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/scored.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")

    def summarize(records: list[dict]) -> dict:
        completed_rows = [row for row in records if row["completed"]]
        return {
            "n": len(records),
            "completed": len(completed_rows),
            "ceiling": sum(1 for row in records if row["hit_ceiling"]),
            "style_all": mean([row["style_distance"] for row in records if row["style_distance"] is not None]),
            "style_completed": mean([row["style_distance"] for row in completed_rows if row["style_distance"] is not None]),
            "words": mean([row["words"] for row in records]),
            "seconds": round(sum(row["seconds"] for row in records), 1),
            "mean_invented": mean([len(row["invented_figures"]) for row in records]),
            "mean_repeat": mean([row["repeat_share"] for row in records]),
        }

    blogs = [row for row in scored if row["arm"] == "A" and row["medium"] == "blog"]
    by_adapter = defaultdict(list)
    for row in blogs:
        by_adapter[row["adapter"]].append(row)
    blog_summary = {name: summarize(rows) for name, rows in by_adapter.items()}
    fresh = [row for row in blogs if row["panel"] == "fresh"]
    reused = [row for row in blogs if row["panel"] == "reused"]
    architecture = [row for row in scored if row["panel"] == "architecture" or row["key"] == "blog-d"]
    arch = defaultdict(list)
    for row in architecture:
        arch[f"{row['adapter']}:{row['key']}:{row['arm']}"].append(row)
    report = {
        "blogs": blog_summary,
        "reused": {name: summarize([row for row in reused if row["adapter"] == name]) for name in by_adapter},
        "fresh": {name: summarize([row for row in fresh if row["adapter"] == name]) for name in ("pass2", "joint-120")},
        "architecture": {key: summarize(rows) for key, rows in arch.items()},
    }
    (EXP / "metrics/summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
