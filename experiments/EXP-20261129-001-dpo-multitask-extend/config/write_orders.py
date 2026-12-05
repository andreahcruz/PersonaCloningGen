"""Record pass 3, 4, and 5 orders before continuation training."""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/metrics/pair_order.json"
OUT = Path(__file__).resolve().parents[1] / "metrics/pair_order.json"


def main() -> None:
    ids = json.loads(OLD.read_text(encoding="utf-8"))["pass_1"]
    if len(ids) != 4000 or len(set(ids)) != 4000:
        raise SystemExit("source order is not 4000 unique ids")
    orders = {}
    for offset, name in ((2, "pass_3"), (3, "pass_4"), (4, "pass_5")):
        shuffled = list(ids)
        random.Random(2984000 + offset).shuffle(shuffled)
        orders[name] = shuffled
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(orders) + "\n", encoding="utf-8")
    print("orders", {key: len(value) for key, value in orders.items()})


if __name__ == "__main__":
    main()
