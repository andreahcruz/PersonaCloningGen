"""Predeclared length and stratum slices. Groups were frozen before these drafts were scored."""
from __future__ import annotations

import json
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_tools.bootstrap_ci import summarize_paired

METRICS = ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "words", "sentence_final")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def as_float(value):
    return float(value) if isinstance(value, bool) else value


def paired(rows_by_id, ids, metric):
    diffs = []
    for prompt_id in ids:
        left = rows_by_id["length_norm_step24"].get(prompt_id)
        right = rows_by_id["full_document_step24"].get(prompt_id)
        if left and right and left.get(metric) is not None and right.get(metric) is not None:
            diffs.append(as_float(left[metric]) - as_float(right[metric]))
    return summarize_paired(diffs, seed=298)


def main() -> None:
    validation = json.loads((EXP / "metrics" / "objective_validation.json").read_text(encoding="utf-8"))
    cutoff = validation["short_long_cutoff_checkpoint250_words"]
    stratum = {row["prompt_id"]: row["stratum"] for row in validation["strata"]}
    prior = {}
    source = ROOT / "experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl"
    for row in read_jsonl(source):
        if row.get("arm") == "checkpoint_250" and row["prompt_id"] in stratum:
            prior[row["prompt_id"]] = len((row.get("answer") or "").split())
    scored = read_jsonl(EXP / "metrics" / "scored.jsonl")
    by = {}
    for row in scored:
        by.setdefault(row["arm"], {})[row["prompt_id"]] = row
    ids = [f"development:{index:02d}" for index in range(24)]
    groups = {
        "dear_saastr": [item for item in ids if stratum[item] == "dear_saastr"],
        "conventional": [item for item in ids if stratum[item] == "conventional"],
        "checkpoint250_short": [item for item in ids if prior[item] <= cutoff],
        "checkpoint250_long": [item for item in ids if prior[item] > cutoff],
    }
    report = {"cutoff_checkpoint250_words": cutoff, "groups": {}}
    for name, members in groups.items():
        report["groups"][name] = {"n": len(members), "metrics": {metric: paired(by, members, metric) for metric in METRICS}}
    stops = {}
    for arm in ("checkpoint_250", "original_dpo", "full_document_step24", "length_norm_step12", "length_norm_step24"):
        rows = [by[arm][item] for item in ids]
        stops[arm] = {
            "cap": sum(bool(row["hit_max_new_tokens"]) for row in rows),
            "end_of_turn": sum(row.get("stop_reason") == "end_of_turn" for row in rows),
            "sentence_final": sum(row["sentence_final"] is True for row in rows),
            "mean_words": sum(row["words"] for row in rows) / len(rows),
        }
    report["stops"] = stops
    (EXP / "metrics" / "length_sensitivity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"groups": {name: value["n"] for name, value in report["groups"].items()}, "stops": stops}, indent=2))


if __name__ == "__main__":
    main()
