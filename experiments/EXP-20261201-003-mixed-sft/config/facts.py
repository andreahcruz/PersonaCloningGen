import json
from pathlib import Path

needles = ["22.5", "31", "9 customer", "April", "1.1", "2.4", "15%", "round number from memory", "$12 million", "$18 million"]
rows = [json.loads(line) for line in Path("experiments/EXP-20261201-003-mixed-sft/raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if not str(row["key"]).startswith("fact"):
        continue
    text = row["answer"]
    found = [needle for needle in needles if needle.casefold() in text.casefold()]
    print("---", row["adapter"], row["key"], found)
    print(text[:500].replace("\n", " / "))
    print()
