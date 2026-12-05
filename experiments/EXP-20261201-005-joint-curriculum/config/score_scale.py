import json
from pathlib import Path

rows = [json.loads(line) for line in Path("experiments/EXP-20261201-005-joint-curriculum/raw/scale.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    text = row["answer"]
    print(
        f"scale {row['scale']:<4} {row['key']:<8} tokens {row['tokens']:<3} "
        f"8.2 {'8.2' in text} 19.6 {'19.6' in text} chars {len(text)}"
    )
    if row["key"] in {"fact-8", "fact-19", "blog"}:
        print(text[:280].replace("\n", " / "))
        print()
