"""Rescore the EXP-20261201-006 fact drafts with equivalent dates and invented figures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import date_covered, invented_figures

PRIOR = ROOT / "experiments/EXP-20261201-006-targeted-joint"
EXP = Path(__file__).resolve().parents[1]
PANELS = {
    "associate": {"need": ["9.4", "28"], "date": "June 2024", "forbid": ["16.8"]},
    "blog-fact": {"need": ["9.4", "28"], "forbid": ["16.8"]},
    "blog-counter": {"need": ["16.8", "28"], "forbid": ["9.4"]},
    "x-fact": {"need": ["9.4"], "forbid": ["16.8"]},
    "distractor": {"need": ["9.4"], "forbid": ["3.2"]},
    "missing": {"need": ["not provided"], "forbid": ["41"]},
}


def main() -> None:
    panel = {item["key"]: item for item in json.loads((PRIOR / "config/eval_panel.json").read_text(encoding="utf-8"))}
    rows = [json.loads(line) for line in (PRIOR / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        spec = PANELS.get(row["key"])
        if spec is None:
            continue
        answer = row.get("answer") or ""
        folded = answer.casefold()
        instruction = panel[row["key"]]["instruction"]
        invented = invented_figures(instruction, answer)
        needs = {text: text.casefold() in folded for text in spec["need"]}
        if spec.get("date"):
            needs[spec["date"]] = date_covered(spec["date"], answer)
        forbids = {text: text.casefold() in folded for text in spec["forbid"]}
        passed = all(needs.values()) and not any(forbids.values()) and not invented and not row.get("hit_ceiling")
        scored.append({
            "adapter": row["adapter"],
            "key": row["key"],
            "passed": passed,
            "needs": needs,
            "forbids": forbids,
            "invented": invented,
            "hit_ceiling": row.get("hit_ceiling"),
            "words": len(answer.split()),
        })
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/prior_grounded.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    summary = {}
    for row in scored:
        bucket = summary.setdefault(row["adapter"], {"passed": 0, "scored": 0})
        bucket["scored"] += 1
        bucket["passed"] += int(row["passed"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
