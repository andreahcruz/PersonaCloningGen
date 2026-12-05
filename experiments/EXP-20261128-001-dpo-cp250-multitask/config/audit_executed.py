"""Audit executed checkpoint-250 rows without printing response text."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
OUT = Path(__file__).resolve().parents[1] / "metrics/executed_audit.json"


def main() -> None:
    rows = [json.loads(line) for line in SFT.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = sorted({key for row in rows for key in row})
    total = len(rows)
    eligible = [row for row in rows if row.get("split") == "train" and row.get("admission") == "admitted"]
    ineligible = [row for row in rows if row not in eligible]
    doc_ids = [row.get("document_id") for row in rows]
    eligible_ids = [row.get("document_id") for row in eligible]
    visits = Counter(doc_ids)
    eligible_visits = Counter(eligible_ids)
    repeated = {key: count for key, count in eligible_visits.items() if count > 1}

    def identity(row):
        payload = json.dumps({
            "document_id": row.get("document_id"),
            "instruction": row.get("instruction"),
            "response": row.get("response") or row.get("output") or row.get("completion"),
            "task": row.get("task"),
            "source": row.get("source"),
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    response_field = Counter()
    for row in rows:
        for name in ("response", "output", "completion", "text", "target"):
            if row.get(name):
                response_field[name] += 1
    unique_identity = {identity(row) for row in eligible}
    by_task = Counter(row.get("task") for row in eligible)
    by_source_task = Counter((row.get("source"), row.get("task")) for row in eligible)
    families = defaultdict(set)
    tokens = Counter()
    words = defaultdict(list)
    prefixes = defaultdict(Counter)
    for row in eligible:
        families[row.get("task")].add(row.get("group_id"))
        tokens[row.get("task")] += int(row.get("supervised_tokens") or 0)
        text = row.get("response") or row.get("output") or row.get("completion") or ""
        words[(row.get("source"), row.get("task"))].append(len(str(text).split()))
        instruction = row.get("instruction") or ""
        prefixes[(row.get("source"), row.get("task"))][instruction.split(":", 1)[0][:80]] += 1
    ineligible_detail = Counter((row.get("source"), row.get("split"), str(row.get("admission")), row.get("task")) for row in ineligible)
    length_summary = {}
    for key, values in words.items():
        ordered = sorted(values)
        length_summary["|".join(str(part) for part in key)] = {
            "n": len(ordered),
            "min": ordered[0],
            "median": ordered[len(ordered) // 2],
            "p90": ordered[int(len(ordered) * 0.9)],
            "max": ordered[-1],
        }
    record = {
        "file_sha256": hashlib.sha256(SFT.read_bytes()).hexdigest(),
        "executed_rows": total,
        "eligible_train_admitted_rows": len(eligible),
        "excluded_rows": len(ineligible),
        "unique_document_ids_all": len(set(doc_ids)),
        "unique_document_ids_eligible": len(set(eligible_ids)),
        "unique_prompt_response_identities_eligible": len(unique_identity),
        "eligible_repeated_document_ids": len(repeated),
        "max_visits_eligible": max(eligible_visits.values()) if eligible_visits else 0,
        "keys": keys,
        "response_fields_present": dict(response_field),
        "eligible_by_task": dict(by_task),
        "eligible_by_source_task": {"|".join(key): count for key, count in by_source_task.items()},
        "eligible_families_by_task": {key: len(value) for key, value in families.items()},
        "supervised_tokens_by_task": dict(tokens),
        "ineligible": {"|".join(key): count for key, count in ineligible_detail.items()},
        "instruction_heads": {("|".join(str(part) for part in key)): dict(value) for key, value in prefixes.items()},
        "chosen_words": length_summary,
        "four_thousand_is_after_exclusion": len(eligible) == 4000 and total == 4016,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
