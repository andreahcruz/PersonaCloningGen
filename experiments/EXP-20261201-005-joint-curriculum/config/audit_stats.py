import json
from collections import Counter
from pathlib import Path

path = Path("experiments/EXP-20261201-005-joint-curriculum/raw/joint.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
kinds = Counter(row["kind"] for row in rows)
tasks = Counter((row["kind"], row.get("task")) for row in rows)
words = Counter()
for row in rows:
    words[row["kind"]] += len(row["output"].split())
real = [row for row in rows if row["kind"] == "realization"]
dollar = [row for row in real if any("$" in item for item in row["required"])]
percent_only = [row for row in real if not any("$" in item for item in row["required"])]
nreq = Counter(len(row["required"]) for row in dollar)
weak = sum(1 for row in dollar if all(item.strip() in {"$1", "$1 million", "100%"} or len(item) <= 2 for item in row["required"]))
syn = [row for row in rows if row.get("target_origin") == "synthetic"]
targets = Counter(row["output"] for row in syn if row["kind"] == "counterfactual")
# structure with numbers stripped
def skeleton(text: str) -> str:
    out = []
    for token in text.split():
        out.append("N" if any(ch.isdigit() for ch in token) else token)
    return " ".join(out)
structures = Counter(skeleton(row["output"]) for row in syn if row["kind"] == "counterfactual")
prompts = Counter(skeleton(row["messages"][-1]["content"]) for row in syn if row["kind"] == "counterfactual")
pairs = Counter(row.get("pair") for row in syn if row["kind"] == "counterfactual")
print(json.dumps({
    "rows": len(rows),
    "kinds": dict(kinds),
    "tasks": {f"{a}|{b}": n for (a, b), n in tasks.items()},
    "words": dict(words),
    "realization": len(real),
    "realization_dollar": len(dollar),
    "realization_no_dollar": len(percent_only),
    "dollar_required_count": dict(nreq),
    "dollar_all_trivial": weak,
    "synthetic": len(syn),
    "counterfactual_unique_targets": len(targets),
    "counterfactual_unique_structures": len(structures),
    "counterfactual_unique_prompt_structures": len(prompts),
    "counterfactual_pairs": len(pairs),
    "structures": dict(structures),
}, indent=2))
