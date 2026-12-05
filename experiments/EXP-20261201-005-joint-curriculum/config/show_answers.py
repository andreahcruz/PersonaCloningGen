import json
from pathlib import Path

rows = json.loads(Path("experiments/EXP-20261201-005-joint-curriculum/metrics/scored.json").read_text(encoding="utf-8"))
print("STYLE")
for row in rows:
    if row.get("key") in {"blog-a", "blog-b", "blog-c", "blog-fact", "blog-counter"} and "style_distance" in row:
        print(f"{row['adapter']:22} {row['key']:14} style {row['style_distance']:6} chars {row['chars']:5} ceiling {row['hit_ceiling']}")
print("\nSOCIAL")
for row in rows:
    if row.get("key") in {"x-topic", "x-fact", "li-topic"} and "chars" in row:
        print(f"{row['adapter']:22} {row['key']:10} chars {row['chars']:5} tokens {row['tokens']:4} ceiling {row['hit_ceiling']}")
print("\nANSWERS")
want = {"repeat", "associate", "blog-fact", "blog-counter", "distractor", "missing", "x-fact", "x-topic"}
for row in rows:
    if "answer" not in row or row["key"] not in want:
        continue
    if row["adapter"] not in {"base", "pass2", "joint-step_0020", "joint-step_0040", "persona-step_0040"}:
        continue
    print("\n==", row["adapter"], row["key"], "chars", row["chars"])
    print(row["answer"][:700].replace("\n", " | "))
