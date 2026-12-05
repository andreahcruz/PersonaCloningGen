import json
from collections import Counter
from pathlib import Path

root = Path("experiments/EXP-20261115-001-complete-document-sft")
train = json.loads((root / "metrics/training.json").read_text(encoding="utf-8"))
print("CHECKPOINTS")
for item in train["checkpoints"]:
    print(item["step"], item["status"], item["verified"], item["adapter_sha256"], item.get("reloaded_loss"))
print("BEST", train["best_checkpoint"])
print("FINAL", train["final_adapter_sha256"], train["final_checkpoint"], train["selected_adapter"])
print("TOKENS", train["supervised_tokens"], "EXAMPLES", train["actual_examples"], "SECONDS", round(train["train_seconds"], 1))
path = root / "raw/frozen_generations.jsonl"
arms = Counter()
budgets = Counter()
stops = Counter()
n = 0
with path.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        n += 1
        row = json.loads(line)
        arms[row.get("arm")] += 1
        budgets[(row.get("medium"), row.get("budget"), row.get("stop_reason"))] += 1
print("GEN_LINES", n)
print("ARMS", dict(arms))
print("BUDGETS")
for key, count in sorted(budgets.items()):
    print(count, key)
launch = json.loads((root / "raw/launch_status.json").read_text(encoding="utf-8"))
print("LAUNCH_KEYS", sorted(launch))
for key in ("status", "phase", "stage", "evaluation", "message"):
    if key in launch:
        print(key, launch[key])
