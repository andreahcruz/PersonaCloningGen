import json
from pathlib import Path

path = Path("experiments/EXP-20261201-005-joint-curriculum/raw/joint.jsonl")
seen = {key: 0 for key in ("realization", "counterfactual", "distractor", "missing", "instruction", "topic", "persona")}
for line in path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    kind = row["kind"]
    if seen.get(kind, 1) >= 1:
        continue
    seen[kind] = 1
    user = row["messages"][-1]["content"][:400].replace("\n", " ")
    target = row["output"][:180].replace("\n", " ")
    print("---", kind, "required", row.get("required"))
    print("USER", user)
    print("TARGET", target)
print("shown", sum(seen.values()))
