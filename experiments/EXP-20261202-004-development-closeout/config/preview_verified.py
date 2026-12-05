"""Write a short preview of the verified-context drafts for the reading."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PRIOR = EXP.parents[1] / "experiments/EXP-20261202-003-model-tournament"
OUT = EXP / "metrics/verified_preview.md"

PHRASES = [
    "vp of marketing", "20k", "steps out", "step out", "recruiting great",
    "12 months", "majority of first", "mask logo", "logo churn", "nrr",
    "monday", "platinum", "saastr ai", "never get to leave", "first renewal",
]


def words(text: str) -> list[str]:
    return (text or "").split()


def copy8(answer: str, excerpt: str) -> int:
    aw = [w.lower() for w in words(answer)]
    ew = [w.lower() for w in words(excerpt)]
    windows = {" ".join(aw[i:i + 8]) for i in range(max(0, len(aw) - 7))}
    return sum(1 for i in range(max(0, len(ew) - 7)) if " ".join(ew[i:i + 8]) in windows)


def main() -> None:
    lines = ["# Verified-context previews", ""]
    rows = [json.loads(line) for line in (EXP / "raw/verified_generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        answer = row.get("answer") or ""
        folded = answer.casefold()
        hits = [phrase for phrase in PHRASES if phrase in folded]
        lines.append(f"## {row['name']} {row['arm']} {row['key']}")
        lines.append(f"words {len(words(answer))} stop {row['stop_reason']} prompt {row['prompt_tokens']} budget {row['output_budget']} copy8 {copy8(answer, row.get('excerpt') or '')}")
        lines.append(f"phrases {hits}")
        lines.append("Excerpt: " + (row.get("excerpt") or ""))
        lines.append("Opening: " + " ".join(words(answer)[:110]))
        lines.append("Ending: " + " ".join(words(answer)[-40:]))
        lines.append("")
    # cached A and B
    lines.append("# Cached baselines")
    lines.append("")
    wanted = {
        ("pass2", "s-founder-blog"), ("pass2", "s-retention-blog"),
        ("dpo735", "s-founder-x"), ("dpo735", "s-founder-linkedin"),
        ("dpo735", "s-retention-x"), ("dpo735", "s-retention-linkedin"),
    }
    with (PRIOR / "raw/generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row.get("name"), row.get("key"))
            if key in wanted and row.get("template") == "direct" and row.get("stage") == "screen":
                answer = row.get("answer") or ""
                lines.append(f"## A {row['name']} {row['key']}")
                lines.append(f"words {len(words(answer))} stop {row.get('stop_reason')}")
                lines.append("Opening: " + " ".join(words(answer)[:110]))
                lines.append("Ending: " + " ".join(words(answer)[-30:]))
                lines.append("")
    with (PRIOR / "raw/architecture_generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row.get("adapter"), row.get("key"))
            if key in wanted and row.get("arm") == "D":
                answer = row.get("answer") or ""
                lines.append(f"## B {row.get('adapter')} {row.get('key')}")
                lines.append(f"words {len(words(answer))} stop {row.get('stop_reason')}")
                lines.append("Opening: " + " ".join(words(answer)[:110]))
                lines.append("Ending: " + " ".join(words(answer)[-30:]))
                lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUT, "chars", OUT.stat().st_size)


if __name__ == "__main__":
    main()
