"""Score the diagnostic generations. Does not generate."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PANEL = {item["key"]: item for item in json.loads((EXP / "config/panel.json").read_text(encoding="utf-8"))}
MONEY = re.compile(r"\$?\d+(?:\.\d+)?\s*(?:million|m)\b", re.I)


def present(text: str, needle: str) -> bool:
    return needle.casefold() in text.casefold()


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        item = PANEL.get(row["key"], {})
        text = row.get("answer") or ""
        need = item.get("need") or []
        forbid = item.get("forbid") or []
        got = [needle for needle in need if present(text, needle)]
        banned = [needle for needle in forbid if present(text, needle)]
        amounts = MONEY.findall(text)
        scored.append({
            "adapter": row["adapter"],
            "key": row["key"],
            "setting": row.get("setting"),
            "tokens": row.get("tokens"),
            "chars": len(text),
            "need_hits": len(got),
            "need_total": len(need),
            "forbid_hits": len(banned),
            "money_strings": " | ".join(amounts[:8]),
            "correct_minus_wrong": row.get("correct_minus_wrong"),
            "prompt_prefix": " ".join(str(part) for part in (row.get("prompt_prefix") or [])),
            "answer": text,
        })
    (EXP / "metrics/scored.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    destination = ROOT / "research_campaign/HISTORICAL_CHECKPOINT_CAPABILITY_COMPARISON.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        fields = [key for key in scored[0] if key != "answer"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key != "answer"} for row in scored)
    for row in scored:
        if row["setting"] != "ladder" or row["need_total"] == 0:
            continue
        print(f"{row['adapter']:14} {row['key']:14} {row['need_hits']}/{row['need_total']} forbid {row['forbid_hits']} money [{row['money_strings']}]")


if __name__ == "__main__":
    main()
