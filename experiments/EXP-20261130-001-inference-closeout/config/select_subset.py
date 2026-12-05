"""Pick a diagnostic 12-title development subset from stored pass-2 drafts."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ending)
rows = []
for line in (ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") != "multitask_pass2":
        continue
    row["words"] = len((row.get("answer") or "").split())
    row["ending"] = ending.classify(row.get("answer") or "")
    row["incomplete"] = row["ending"] in ending.HIGH_CONFIDENCE
    row["dear"] = "dear saastr" in (row.get("title") or "").casefold()
    rows.append(row)
rows.sort(key=lambda row: row["prompt_id"])
for row in rows:
    print(row["prompt_id"], row["stop_reason"], row.get("generated_tokens"), row["words"], row["ending"], "dear" if row["dear"] else "", row["title"][:70])
