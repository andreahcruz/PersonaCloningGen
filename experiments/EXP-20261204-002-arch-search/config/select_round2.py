"""Pick round-2 adapters from the round-1 factorial.

The rule keeps a context-free control and at least one adapter from each
retrieval family. It is a continuation rule, not a quality score.
"""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def better(row: dict, other: dict) -> bool:
    if other is None:
        return True
    if row["joint_success"] != other["joint_success"]:
        return row["joint_success"] > other["joint_success"]
    left = row["style_distance"] if row["style_distance"] is not None else 999
    right = other["style_distance"] if other["style_distance"] is not None else 999
    return left < right


def main() -> None:
    table = json.loads((EXP / "metrics/round1_table.json").read_text(encoding="utf-8"))
    chosen = []
    reasons = []
    for spec in ("blog", "linkedin", "x", "joint"):
        cells = [row for row in table if row["specialization"] == spec]
        # Joint rows are one per medium. Average them so the adapter is one unit.
        by_id = {}
        for row in cells:
            by_id.setdefault(row["config_id"], []).append(row)
        summary = []
        for config_id, rows in by_id.items():
            summary.append({
                "config_id": config_id,
                "retrieval": rows[0]["retrieval"],
                "profile": rows[0]["profile"],
                "style": rows[0]["style"],
                "format": rows[0]["format"],
                "joint_success": sum(row["joint_success"] for row in rows) / len(rows),
                "style_distance": sum(row["style_distance"] or 0 for row in rows) / len(rows),
                "finished": sum(row["finished"] for row in rows) / len(rows),
                "token_cap": sum(row["token_cap"] for row in rows),
            })
        kept = []
        control = next(row for row in summary if row["retrieval"] == "none" and not row["profile"] and not row["style"] and not row["format"])
        kept.append(control["config_id"])
        reasons.append({"id": control["config_id"], "reason": "context-free control"})
        for retrieval in ("none", "dense", "lightrag"):
            pool = [row for row in summary if row["retrieval"] == retrieval and row["config_id"] not in kept]
            best = None
            for row in pool:
                if better(row, best):
                    best = row
            if best is not None:
                kept.append(best["config_id"])
                reasons.append({"id": best["config_id"], "reason": f"best {retrieval} in {spec} on the round-1 panel"})
        rest = [row for row in summary if row["config_id"] not in kept]
        rest.sort(key=lambda row: (-row["joint_success"], row["style_distance"]))
        for row in rest:
            if len(kept) >= 6:
                break
            kept.append(row["config_id"])
            reasons.append({"id": row["config_id"], "reason": f"next {spec} candidate by joint success then style distance"})
        chosen.extend(kept)
    (EXP / "raw/round2_ids.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    (EXP / "metrics/round2_selection.json").write_text(json.dumps(reasons, indent=2), encoding="utf-8")
    print(json.dumps({"kept": len(chosen)}, indent=2))


if __name__ == "__main__":
    main()
