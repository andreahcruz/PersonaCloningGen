import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
WORD = re.compile(r"\S+")
rows = [json.loads(line) for line in (EXP / "MATCHED_GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
print("n", len(rows))
by_arm = {}
for row in rows:
    by_arm.setdefault(row["arm"], []).append(row["generated_tokens_including_stop"])
for arm, vals in by_arm.items():
    vals.sort()
    print(arm, "min", vals[0], "median", vals[len(vals)//2], "max", vals[-1], "gt500", sum(v > 500 for v in vals), "eos", sum(1 for r in rows if r["arm"]==arm and r["stop_reason"]=="eos"))

def take(text, start, count):
    tokens = WORD.findall(text)
    return " ".join(tokens[start:start+count]), len(tokens)

parts = []
for index in range(1, 13):
    group = [row for row in rows if row["panel_index"] == index and row["seed"] == 260]
    title = group[0]["title"]
    parts.append(f"\n## {index}. {title}\n")
    for row in sorted(group, key=lambda item: item["arm"]):
        opening, nwords = take(row["answer"], 0, 120)
        later, _ = take(row["answer"], 400, 80)
        parts.append(f"### {row['arm']} seed 260 tokens {row['generated_tokens_including_stop']} words {nwords} stop {row['stop_reason']}\n")
        parts.append("OPENING\n" + opening + "\n")
        if nwords > 450:
            parts.append("AFTER WORD 400\n" + later + "\n")
out = EXP / "raw" / "reading_seed260.md"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(parts), encoding="utf-8")
print("chars", out.stat().st_size)
