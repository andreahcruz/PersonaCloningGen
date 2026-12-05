"""Matched contrasts and a non-dominated set. No weighted score."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, matrix  # noqa: E402

FACTORS = ("retrieval", "profile", "style", "format")


def load_scored(names: list[str]) -> list[dict]:
    rows = []
    for name in names:
        path = EXP / "raw" / f"scored_{name}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def config_map() -> dict:
    return {row["id"]: row for row in matrix()}


def paired(left: list[dict], right: list[dict], metric: str) -> dict | None:
    right_by_id = {row["prompt_id"]: row for row in right}
    diffs = []
    for row in left:
        other = right_by_id.get(row["prompt_id"])
        if other is None or row[metric] is None or other[metric] is None:
            continue
        diffs.append(float(row[metric]) - float(other[metric]))
    if not diffs:
        return None
    mean = sum(diffs) / len(diffs)
    variance = sum((value - mean) ** 2 for value in diffs) / max(1, len(diffs) - 1)
    se = math.sqrt(variance / len(diffs)) if len(diffs) > 1 else None
    return {"n": len(diffs), "mean_diff": mean, "se": se}


def contrasts(scored: list[dict]) -> list[dict]:
    configs = config_map()
    by_cell = defaultdict(list)
    for row in scored:
        if row["config_id"] not in configs:
            continue
        by_cell[(row["config_id"], row["medium"])].append(row)
    results = []
    ids = [row["id"] for row in matrix()]
    for medium in ("blog", "linkedin", "x"):
        present = [config_id for config_id in ids if (config_id, medium) in by_cell]
        for left_id in present:
            for right_id in present:
                if left_id >= right_id:
                    continue
                left = configs[left_id]
                right = configs[right_id]
                changed = [factor for factor in FACTORS if left[factor] != right[factor]]
                if len(changed) != 1:
                    continue
                factor = changed[0]
                metrics = {}
                for metric in ("joint_success", "style_distance", "perspective_distance", "finished", "platform_ok", "copy_fail"):
                    metrics[metric] = paired(by_cell[(left_id, medium)], by_cell[(right_id, medium)], metric)
                results.append({
                    "medium": medium,
                    "factor": factor,
                    "left": left_id,
                    "right": right_id,
                    "left_value": left[factor],
                    "right_value": right[factor],
                    "metrics": metrics,
                })
    return results


def pareto(table: list[dict]) -> list[dict]:
    kept = []
    for row in table:
        dominated = False
        for other in table:
            if other is row or other["medium"] != row["medium"]:
                continue
            better_or_equal = (
                other["joint_success"] >= row["joint_success"]
                and (other["style_distance"] or 99) <= (row["style_distance"] or 99)
                and (other["perspective_distance"] or 99) <= (row["perspective_distance"] or 99)
                and other["platform_ok"] >= row["platform_ok"]
                and other["copy_fail"] <= row["copy_fail"]
            )
            strictly = (
                other["joint_success"] > row["joint_success"]
                or (other["style_distance"] or 99) < (row["style_distance"] or 99)
                or (other["perspective_distance"] or 99) < (row["perspective_distance"] or 99)
                or other["platform_ok"] > row["platform_ok"]
                or other["copy_fail"] < row["copy_fail"]
            )
            if better_or_equal and strictly:
                dominated = True
                break
        if not dominated:
            kept.append({
                "config_id": row["config_id"],
                "medium": row["medium"],
                "n": row["n"],
                "joint_success": row["joint_success"],
                "style_distance": row["style_distance"],
                "perspective_distance": row["perspective_distance"],
                "platform_ok": row["platform_ok"],
                "copy_fail": row["copy_fail"],
                "seconds_mean": row["seconds_mean"],
            })
    return kept


def unmeasured() -> list[dict]:
    present = {(row["retrieval"], row["profile"], row["style"], row["format"], medium) for row in matrix() for medium in row["mediums"]}
    missing = []
    for retrieval in ("none", "dense", "lightrag"):
        for profile in (False, True):
            for style in (False, True):
                for formatting in (False, True):
                    for medium in ("blog", "linkedin", "x"):
                        key = (retrieval, profile, style, formatting, medium)
                        if key not in present:
                            missing.append({
                                "retrieval": retrieval,
                                "profile": profile,
                                "style": style,
                                "format": formatting,
                                "medium": medium,
                            })
    return missing


def main() -> None:
    names = sys.argv[1:] or ["round1"]
    scored = load_scored(names)
    table_name = names[-1]
    table = json.loads((EXP / "metrics" / f"{table_name}_table.json").read_text(encoding="utf-8"))
    payload = {
        "contrasts": contrasts(scored),
        "pareto": pareto(table),
        "unmeasured_cells": unmeasured(),
        "scored_rows": len(scored),
        "panels": names,
    }
    (EXP / "metrics" / f"{table_name}_contrasts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "contrasts": len(payload["contrasts"]),
        "pareto": len(payload["pareto"]),
        "unmeasured": len(payload["unmeasured_cells"]),
    }))


if __name__ == "__main__":
    main()
