import json
from pathlib import Path

src = Path(__file__).resolve().parents[1] / "raw" / "prompt_pilot_generations.jsonl"
dst = Path(__file__).resolve().parents[1] / "raw" / "prompt_pilot_previews.txt"
rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
parts = []
for row in rows:
    answer = row["answer"].replace("\n", " | ")
    head = answer[:420]
    tail = answer[-180:]
    parts.append(
        f"## {row['id']} | {row['words']} words | {row['stop_reason']}\n"
        f"topic: {row['topic']}\n"
        f"{head}\n"
        f"... {tail}\n"
    )
dst.write_text("\n".join(parts), encoding="utf-8")
print(dst, "chars", dst.stat().st_size)
