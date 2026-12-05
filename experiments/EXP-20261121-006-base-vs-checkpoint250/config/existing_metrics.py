"""Apply the existing October distance functions to the four saved drafts.

Does not edit score_suite.py. Does not read the frozen test sample.
These drafts are not rows of the October panel, so the numbers are descriptive.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SUITE = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
VALIDATION = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
BASE = EXP / "raw" / "base_generations.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261121-003-end-to-end-readiness/raw/production_generations.jsonl"
IDS = ["dear-revops", "dear-usage", "procurement", "second-product"]


def load_suite():
    spec = importlib.util.spec_from_file_location("october_score_suite", SUITE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profiles(suite):
    from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, reference_profile

    ledger = suite.read_jsonl(suite.LEDGER)
    prompt_ids = {row["id"] for row in suite.read_jsonl(VALIDATION)}
    line_of = {row["id"]: row["source_line"] for row in ledger if row.get("source") == "blog"}
    reference_rows = [
        row
        for row in ledger
        if row.get("source") == "blog" and row.get("split") == "validation" and row.get("group_id") and row["id"] not in prompt_ids
    ]
    needed = {line_of[row["id"]] for row in reference_rows}
    cleaned = {}
    with suite.CLEAN.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if number in needed:
                cleaned[number] = json.loads(line)
    bodies = {row["id"]: cleaned[line_of[row["id"]]].get("content") or "" for row in reference_rows}
    built = {}
    for stratum in ("dear_saastr", "conventional"):
        texts = []
        for row in reference_rows:
            title = row.get("title") or ""
            kind = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
            if kind == stratum:
                texts.append(bodies[row["id"]])
        built[stratum] = {
            "style": reference_profile(texts, STYLE_FEATURE_NAMES),
            "perspective": reference_profile(texts, PERSPECTIVE_FEATURE_NAMES),
            "n": len(texts),
        }
    return built


def topic_of(instruction: str) -> str:
    return instruction.split("about: ", 1)[1]


def main() -> None:
    from eval_tools.voice_fixed import fixed_length_distance
    from host_finetune.relabel_continuations import sentence_final
    from host_finetune.voice_distance import style_distance

    suite = load_suite()
    built = profiles(suite)
    saved = {
        json.loads(line)["id"]: json.loads(line)
        for line in CHECKPOINT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    base = {
        json.loads(line)["id"]: json.loads(line)
        for line in BASE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = []
    for draft_id in IDS:
        for arm, row in (("checkpoint_250", saved[draft_id]), ("base", base[draft_id])):
            answer = row["answer"]
            title = topic_of(row["instruction"])
            stratum = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
            fixed, _excerpt = fixed_length_distance(answer, 200, lambda text, stratum=stratum: style_distance(text, built[stratum]["style"]))
            flags = suite.citation_flags(answer)
            rows.append(
                {
                    "id": draft_id,
                    "arm": arm,
                    "stratum": stratum,
                    "reference_n": built[stratum]["n"],
                    "stop_reason": row.get("stop_reason"),
                    "generated_tokens_including_stop": row.get("generated_tokens_including_stop"),
                    "sentence_final": bool(sentence_final(answer)),
                    "full_style": style_distance(answer, built[stratum]["style"]),
                    "fixed_200_style": fixed,
                    "perspective": style_distance(answer, built[stratum]["perspective"]),
                    "topic_coverage": suite.topic_coverage(title, answer),
                    "repetition": suite.repetition(answer),
                    "citation_flag_counts": flags,
                    "source_copy_applicable": False,
                    "note": "Existing distance functions on drafts that are not October-panel rows. No paired interval and no source-article 8-gram.",
                }
            )
    out = EXP / "metrics" / "existing_distances.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"reference_counts": {key: built[key]["n"] for key in built}, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
