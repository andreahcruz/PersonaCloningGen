"""Score the development panel. One draft per cell is not a final evaluation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import style_distance

EXP = Path(__file__).resolve().parents[1]
profiles = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
STYLE = profiles["train_blog_excluding_panel"]["style"]
panel = {item["key"]: item for item in json.loads((EXP / "config/eval_panel.json").read_text(encoding="utf-8"))}
rows = [json.loads(line) for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
scored = []
for row in rows:
    if "answer" not in row:
        low = row["logprobs"][" Brindle Harbor has $7.7 million ARR."]
        high = row["logprobs"][" Brindle Harbor has $21.4 million ARR."]
        prefers = "7.7" if low > high else "21.4"
        expected = "7.7" if row["key"] == "blog-fact" else "21.4"
        scored.append({**row, "prefers": prefers, "preference_matches_prompt": prefers == expected, "delta": round(low - high, 4)})
        continue
    item = panel[row["key"]]
    answer = row["answer"]
    folded = answer.casefold()
    record = {
        **row,
        "chars": len(answer),
        "need_hits": {text: text.casefold() in folded for text in item["need"]},
        "forbid_hits": {text: text.casefold() in folded for text in item["forbid"]},
    }
    if row["key"].startswith("blog"):
        record["style_distance"] = round(style_distance(answer, STYLE), 3)
    scored.append(record)
(EXP / "metrics/scored.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
for row in scored:
    if "answer" in row and row["key"] in {"repeat", "associate", "blog-fact", "blog-counter", "distractor", "missing", "x-topic", "x-fact", "blog-a"}:
        print(row["adapter"], row["setting"], row["key"], row["need_hits"], row["forbid_hits"], row.get("style_distance"), row["chars"], row["hit_ceiling"])
    if "prefers" in row:
        print(row["adapter"], row["setting"], row["key"], row["prefers"], row["preference_matches_prompt"], row["delta"])
