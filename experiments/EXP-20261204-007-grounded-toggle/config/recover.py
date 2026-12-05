"""Read saved Joint735 drafts. Does not load a model and does not generate."""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HIST = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval"
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.numeric_grounding import evaluate_numeric_grounding  # noqa: E402
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402

WORD = __import__("re").compile(r"[A-Za-z0-9']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has",
    "write", "post", "blog", "jason", "lemkin", "style",
}


def words(text: str) -> set[str]:
    return {word.casefold() for word in WORD.findall(text or "") if len(word) > 3 and word.casefold() not in STOP}


def load_rows() -> dict[tuple, dict]:
    found = {}
    for line in (HIST / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("adapter") != "dpo735":
            continue
        found[(row["arm"], row["key"])] = row
    return found


def main() -> None:
    context = json.loads((HIST / "metrics/frozen_context.json").read_text(encoding="utf-8"))["requests"]
    rows = load_rows()
    e_keys = sorted(key for arm, key in rows if arm == "E")
    packet = []
    summary = defaultdict(lambda: {
        "n": 0,
        "e_numbers_in_evidence": 0,
        "c_numbers_in_evidence": 0,
        "e_extra": 0,
        "c_extra": 0,
        "e_overlap": [],
        "c_overlap": [],
        "copy8": 0,
    })
    for key in e_keys:
        evidence = ((context.get(key) or {}).get("dense") or {}).get("text") or ""
        none = rows[("C", key)]
        dense = rows[("E", key)]
        medium = dense["medium"]
        bucket = summary[medium]
        bucket["n"] += 1
        for label, row, counter in (
            ("none", none, "c"),
            ("dense", dense, "e"),
        ):
            text = row.get("answer") or ""
            numeric = evaluate_numeric_grounding(text, row.get("prompt") or "", [], enabled=True, extra_texts=[evidence])
            overlap = len(words(evidence) & words(text))
            bucket[f"{counter}_overlap"].append(overlap)
            if numeric.get("unsupported"):
                bucket[f"{counter}_extra"] += 1
            request_only = evaluate_numeric_grounding(text, row.get("prompt") or "", [], enabled=True)
            in_evidence = [
                item for item in (request_only.get("unsupported") or [])
                if item.get("canonical") not in {x.get("canonical") for x in (numeric.get("unsupported") or [])}
            ]
            if in_evidence:
                bucket[f"{counter}_numbers_in_evidence"] += 1
            if label == "dense" and longest_shared_word_span(text, evidence) >= 8:
                bucket["copy8"] += 1
            if medium != "blog" or label == "dense":
                packet.append({
                    "key": key,
                    "medium": medium,
                    "arm": label,
                    "prompt": row.get("prompt"),
                    "chars": row.get("characters"),
                    "finished": row.get("finished"),
                    "topic_code": row.get("topic_code"),
                    "style": row.get("style_distance"),
                    "seconds": row.get("seconds"),
                    "overlap": overlap,
                    "quantities_only_in_evidence": [item.get("surface") or item.get("canonical") for item in in_evidence],
                    "quantities_outside_request_and_evidence": [item.get("surface") or item.get("canonical") for item in (numeric.get("unsupported") or [])][:8],
                    "evidence": evidence[:500],
                    "text": text if medium != "blog" else text[:700],
                })
    out = {}
    for medium, bucket in summary.items():
        out[medium] = {
            "n": bucket["n"],
            "dense_posts_using_an_evidence_quantity": bucket["e_numbers_in_evidence"],
            "nocontext_posts_using_an_evidence_quantity": bucket["c_numbers_in_evidence"],
            "dense_posts_with_quantity_outside_both": bucket["e_extra"],
            "nocontext_posts_with_quantity_outside_both": bucket["c_extra"],
            "dense_evidence_word_overlap_mean": round(statistics.fmean(bucket["e_overlap"]), 2),
            "nocontext_evidence_word_overlap_mean": round(statistics.fmean(bucket["c_overlap"]), 2),
            "dense_eight_word_evidence_copy": bucket["copy8"],
        }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/subset_grounding.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/matched_subset_reading.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
