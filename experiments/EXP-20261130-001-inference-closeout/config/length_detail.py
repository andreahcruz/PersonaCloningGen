"""Length and ending detail for stored multitask pass-2 independent drafts."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ending)
indep = ROOT / "experiments/EXP-20261129-002-independent-adapter-selection"
raw = {}
for line in (indep / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") == "multitask_pass2":
        raw[(row["panel_index"], row["seed"])] = row
scored = []
for line in (indep / "metrics/scored.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") == "multitask_pass2":
        scored.append(row)

def mean(values):
    values = [float(value) for value in values if value is not None]
    return None if not values else round(sum(values) / len(values), 4)

joined = []
for row in scored:
    source = raw[(row["panel_index"], row["seed"])]
    joined.append({**row, "generated_tokens": source["generated_tokens"], "stop_reason": source["stop_reason"]})
incomplete = [row for row in joined if row["high_confidence_incomplete"]]
print(json.dumps({
    "n": len(joined),
    "full_style": mean([row["full_style"] for row in joined]),
    "fixed_200": mean([row["fixed_200_style"] for row in joined]),
    "fixed_400": mean([row["fixed_400_style"] for row in joined]),
    "citations": mean([row["citation_artifact"] for row in joined]),
    "citation_count": sum(bool(row["citation_artifact"]) for row in joined),
    "incomplete": len(incomplete),
    "incomplete_by_stop": dict(Counter(row["stop_reason"] for row in incomplete)),
    "incomplete_by_class": dict(Counter(row["ending_class"] for row in incomplete)),
    "incomplete_class_by_stop": {
        stop: dict(Counter(row["ending_class"] for row in incomplete if row["stop_reason"] == stop))
        for stop in ("token_cap", "end_of_turn")
    },
    "style_eot": mean([row["full_style"] for row in joined if row["stop_reason"] == "end_of_turn"]),
    "style_cap": mean([row["full_style"] for row in joined if row["stop_reason"] == "token_cap"]),
    "words_eot": mean([row["words"] for row in joined if row["stop_reason"] == "end_of_turn"]),
    "words_cap": mean([row["words"] for row in joined if row["stop_reason"] == "token_cap"]),
    "fixed200_eot": mean([row["fixed_200_style"] for row in joined if row["stop_reason"] == "end_of_turn"]),
    "fixed200_cap": mean([row["fixed_200_style"] for row in joined if row["stop_reason"] == "token_cap"]),
}, indent=2))
