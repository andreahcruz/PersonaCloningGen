"""Copy cached step-735 confirmation drafts when the settings match."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261202-003-model-tournament/raw/generations.jsonl"
EXPECTED_HASH = "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43"
kept = []
seen = {}
with SOURCE.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("name") != "dpo735" or row.get("stage") != "confirmation":
            continue
        if row.get("medium") not in {"x", "linkedin"} or row.get("template") != "direct":
            continue
        problems = []
        if row.get("adapter_hash") != EXPECTED_HASH:
            problems.append("hash")
        if float(row.get("temperature", -1)) != 0.7 or float(row.get("top_p", -1)) != 0.9:
            problems.append("sampling")
        if float(row.get("repetition_penalty", -1)) != 1.15:
            problems.append("penalty")
        prefix = row.get("prompt_prefix") or []
        if prefix[:3] != [128000, 128006, 9125]:
            problems.append("prefix")
        if row.get("output_budget") != 4096 - int(row.get("prompt_tokens") or 0):
            problems.append("budget")
        seen[row["key"]] = problems
        if not problems:
            kept.append(row)
(EXP / "raw").mkdir(parents=True, exist_ok=True)
(EXP / "raw/panel_a_step735.jsonl").write_text(
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8",
)
print(json.dumps({"kept": len(kept), "keys": seen}, indent=2))
