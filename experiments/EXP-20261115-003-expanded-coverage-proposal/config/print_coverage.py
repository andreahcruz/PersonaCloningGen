import collections
import json
from pathlib import Path

root = Path("experiments/EXP-20261115-003-expanded-coverage-proposal")
report = json.loads((root / "metrics/coverage.json").read_text(encoding="utf-8"))
print("CLEANED", json.dumps(report["cleaned"], indent=2))
print("ADMITTED", json.dumps(report["admitted_from_ledger"], indent=2))
print("UNUSED", json.dumps({k: report["unused_blogs"][k] for k in report["unused_blogs"] if k != "admitted_train"}, indent=2))
print("UNUSED_TRAIN")
for row in report["unused_blogs"]["admitted_train"]:
    print(row["id"], row["words"], row["supervised_tokens"], row["title"][:80])
print("REPOSTS", report["reposts"])
print("SHORT", json.dumps(report["short_posts"], indent=2))
print("INHERITED", report["short_posts_with_existing_split"])
print("PROPOSED", json.dumps(report["short_style_new_families_proposed_split"], indent=2))
reasons = {k: v for k, v in report["exclusion_reasons"].items() if k.startswith("blog:")}
print("BLOG REASONS", json.dumps(reasons, indent=2))
