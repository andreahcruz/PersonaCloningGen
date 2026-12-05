"""Write a fixed sample of saved pairs for reading. Does not relabel them."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
LABEL_REASONS = {
    "length_hard", "length_band", "numbers_hard", "numbers_soft", "too_similar_hard",
    "too_similar", "no_shared_words", "rewrite_not_sentence_final", "entities_heuristic", "negation",
}


def main() -> None:
    audit = json.loads((EXP / "metrics/rejection_audit.json").read_text(encoding="utf-8"))["rows"]
    full = {
        json.loads(line)["pair_id"]: json.loads(line)
        for line in (EXP / "CONTRASTIVE_PAIR_CANDIDATES.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    by_id = {row["pair_id"]: row for row in audit}

    def causes(row: dict) -> list[str]:
        return [reason for reason in row["reasons"] if reason in LABEL_REASONS]

    picks: list[str] = []
    suitable = [row["pair_id"] for row in audit if row["label"] == "SUITABLE_CANDIDATE"]
    picks.extend(suitable[:10])
    groups = {
        "entity_only": lambda row: causes(row) == ["entities_heuristic"],
        "too_similar": lambda row: causes(row) == ["too_similar"],
        "numbers": lambda row: "numbers_soft" in causes(row) or "numbers_hard" in causes(row),
        "length": lambda row: "length_band" in causes(row) or "length_hard" in causes(row),
        "copy": lambda row: "too_similar_hard" in causes(row),
        "cut": lambda row: "rewrite_not_sentence_final" in causes(row),
    }
    wanted = {"entity_only": 6, "too_similar": 4, "numbers": 6, "length": 3, "copy": 6, "cut": 5}
    for name, test in groups.items():
        taken = 0
        for medium in ("blog", "linkedin", "x"):
            for row in audit:
                if taken >= wanted[name] or row["pair_id"] in picks or row["medium"] != medium or not test(row):
                    continue
                picks.append(row["pair_id"])
                taken += 1
    lines = ["# Read sample", ""]
    for pair_id in picks:
        row = full[pair_id]
        meta = by_id[pair_id]
        lines.append(f"## {pair_id} {row['medium']} {row['label']} attempt {row.get('attempt')}")
        lines.append(f"reasons: {', '.join(meta['reasons']) or 'none'}")
        lines.append(f"ratio {meta['word_ratio']} shared {meta['shared_run']} numbers {meta['numeric_jaccard']} entities {meta['entity_jaccard']}")
        lines.append(f"dropped content numbers: {meta['dropped_content_numbers']}")
        lines.append(f"added content numbers: {meta['added_content_numbers']}")
        lines.append("")
        lines.append("AUTHENTIC")
        lines.append(row["authentic_text"])
        lines.append("")
        lines.append("REWRITE")
        lines.append(row["rewrite_text"])
        lines.append("")
    (EXP / "raw/read_sample.md").write_text("\n".join(lines), encoding="utf-8")
    print(len(picks), "pairs")


if __name__ == "__main__":
    main()
