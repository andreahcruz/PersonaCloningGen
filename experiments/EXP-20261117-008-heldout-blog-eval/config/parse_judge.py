import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw/blind_judge.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
wins = {"checkpoint_250": 0, "all_blog": 0, "tie": 0, "unparsed": 0}
for row in rows:
    match = re.search(r"\{.*\}", row["raw"], flags=re.S)
    winner = None
    if match:
        try:
            payload = json.loads(match.group(0))
            winner = payload.get("winner")
        except json.JSONDecodeError:
            winner = None
    arm = None
    if winner in {"A", "B"}:
        arm = row["label_to_arm"][winner]
        wins[arm] += 1
    elif winner == "tie":
        wins["tie"] += 1
    else:
        wins["unparsed"] += 1
    print(row["prompt_id"], winner, arm)
print(wins)
