import json
import sys
from pathlib import Path

stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
path = Path(__file__).resolve().parents[1] / "metrics" / f"{stage}_summary.json"
payload = json.loads(path.read_text(encoding="utf-8"))
print("profiles", payload["profiles"])
for row in payload["contrasts"]:
    if row["stratum"] != "all" and "--all" not in sys.argv:
        continue
    print(
        f"{row['metric']:28} {row['stratum']:14} {row['left']:22} -> {row['right']:22} "
        f"n={row['n']:3} mean={row['mean_diff']:+.3f} ci=[{row['ci_low']:+.3f},{row['ci_high']:+.3f}]"
    )
