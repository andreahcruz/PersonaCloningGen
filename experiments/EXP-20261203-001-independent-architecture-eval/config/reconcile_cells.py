"""Reconcile every planned independent cell. Does not generate."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EXPECTED = {
    "base": "base:f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
    "pass2": "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
    "dpo735": "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43",
}


def routed(medium: str) -> str:
    return "pass2" if medium == "blog" else "dpo735"


def planned(sample: list[dict]) -> list[dict]:
    rows = []
    for item in sample:
        subset = bool(item.get("architecture_subset"))
        arms = [("base", "A")]
        if subset:
            arms.extend([("base", arm) for arm in ("F", "G", "H", "I")])
        arms.append(("pass2", "B"))
        if subset:
            arms.append(("pass2", "D"))
            if routed(item["medium"]) == "pass2":
                arms.extend([("pass2", arm) for arm in ("J", "K", "L")])
        arms.append(("dpo735", "C"))
        if subset:
            arms.append(("dpo735", "E"))
            if routed(item["medium"]) == "dpo735":
                arms.extend([("dpo735", arm) for arm in ("J", "K", "L")])
        for adapter, arm in arms:
            rows.append({
                "adapter": adapter,
                "arm": arm,
                "key": item["key"],
                "medium": item["medium"],
                "seed": item["seed"],
                "prompt": item["prompt"],
            })
    return rows


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def valid_settings(row: dict, expected_prompt: str, expected_seed: int) -> list[str]:
    problems = []
    decoding = row.get("decoding") or {}
    if row.get("model_hash") != EXPECTED[row.get("adapter")]:
        problems.append("model_hash")
    if row.get("prompt") != expected_prompt:
        problems.append("prompt")
    if int(row.get("seed") or -1) != int(expected_seed):
        problems.append("seed")
    if float(decoding.get("temperature") or -1) != 0.7:
        problems.append("temperature")
    if float(decoding.get("top_p") or -1) != 0.9:
        problems.append("top_p")
    if float(decoding.get("repetition_penalty") or -1) != 1.15:
        problems.append("repetition_penalty")
    if int(decoding.get("limit") or -1) != 4096:
        problems.append("limit")
    if row.get("evaluator") != "completion-assessment.v2":
        problems.append("evaluator")
    if row.get("answer") is None:
        problems.append("answer")
    return problems


def main() -> None:
    sample = json.loads((EXP / "INDEPENDENT_SAMPLE_MANIFEST.json").read_text(encoding="utf-8"))["requests"]
    cells = planned(sample)
    generations = load_jsonl(EXP / "raw/generations.jsonl")
    missing = load_jsonl(EXP / "raw/missing.jsonl")
    by_gen = {}
    duplicate = Counter()
    for row in generations:
        key = (row.get("adapter"), row.get("arm"), row.get("key"))
        duplicate[key] += 1
        by_gen.setdefault(key, row)
    by_missing = {}
    for row in missing:
        by_missing.setdefault((row.get("adapter"), row.get("arm"), row.get("key")), row)
    out_rows = []
    counts = Counter()
    for cell in cells:
        identity = (cell["adapter"], cell["arm"], cell["key"])
        saved = by_gen.get(identity)
        missed = by_missing.get(identity)
        if saved and duplicate[identity] > 1:
            status = "duplicate"
            detail = f"{duplicate[identity]} copies"
        elif saved:
            problems = valid_settings(saved, cell["prompt"], cell["seed"])
            status = "valid" if not problems else "invalid"
            detail = ",".join(problems)
        elif missed and missed.get("reason") == "required context missing":
            status = "missing_retrieval"
            detail = ",".join(missed.get("omitted") or [])
        elif missed:
            status = "blocked"
            detail = missed.get("reason") or ""
        else:
            status = "pending"
            detail = ""
        counts[(cell["adapter"], cell["arm"], cell["medium"], status)] += 1
        out_rows.append({
            "adapter": cell["adapter"],
            "architecture_id": cell["arm"],
            "medium": cell["medium"],
            "request_id": cell["key"],
            "seed": cell["seed"],
            "status": status,
            "detail": detail,
        })
    extra = [key for key in by_gen if key not in {(row["adapter"], row["arm"], row["key"]) for row in cells}]
    destination = EXP / "INDEPENDENT_CELL_RECONCILIATION.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    summary = {
        "planned": len(cells),
        "saved_rows": len(generations),
        "unique_saved": len(by_gen),
        "status": dict(Counter(row["status"] for row in out_rows)),
        "extra_saved": [list(item) for item in extra],
        "by_arm": {f"{a}|{b}|{c}|{d}": n for (a, b, c, d), n in sorted(counts.items())},
    }
    (EXP / "metrics/cell_reconciliation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["status"]))
    print("planned", len(cells), "extra", len(extra))


if __name__ == "__main__":
    main()
