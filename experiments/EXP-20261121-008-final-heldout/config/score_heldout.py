"""Score the 64 held-out drafts with the existing functions.

Does not edit those functions and does not combine them into one quality score.
Paired differences are checkpoint 250 minus base. One seed per title, clustered
by group_id.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SUITE = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261120-001-style-first-panel/config"))

from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)
from panel import local_coherence  # noqa: E402


def load_suite():
    spec = importlib.util.spec_from_file_location("score_suite_heldout", SUITE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    suite = load_suite()
    sample = read_jsonl(TEST)
    drafts = read_jsonl(EXP / "FINAL_GENERATIONS.jsonl")
    if len(drafts) != 64:
        raise SystemExit(f"expected 64 drafts, found {len(drafts)}")
    prompt_ids = {row["id"] for row in sample}
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    reference_rows = [
        row for row in read_jsonl(LEDGER)
        if row.get("source") == "blog" and row.get("split") == "validation" and row.get("group_id") and row["id"] not in prompt_ids
    ]
    bodies = {row["id"]: cleaned[line_of[row["id"]]].get("content") or "" for row in reference_rows}
    bodies.update({row["id"]: cleaned[line_of[row["id"]]].get("content") or "" for row in sample})
    profiles = {}
    for stratum in ("dear_saastr", "conventional"):
        texts = []
        for row in reference_rows:
            title = row.get("title") or ""
            kind = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
            if kind == stratum:
                texts.append(bodies[row["id"]])
        profiles[stratum] = {
            "style": reference_profile(texts, STYLE_FEATURE_NAMES),
            "perspective": reference_profile(texts, PERSPECTIVE_FEATURE_NAMES),
            "n": len(texts),
        }
    rows = []
    by_key = {}
    for draft in drafts:
        answer = draft["answer"]
        stratum = draft["stratum"]
        source = bodies[draft["source_id"]]
        flags = suite.citation_flags(answer)
        source_lower = source.lower()
        artifact = (
            ("t.co/" in answer.lower() and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer.lower() and "pic.twitter.com" not in source_lower)
            or ("http://" in answer.lower() or "https://" in answer.lower()) and ("http://" not in source_lower and "https://" not in source_lower)
        )
        fixed200, _ = fixed_length_distance(answer, 200, lambda text, stratum=stratum: style_distance(text, profiles[stratum]["style"]))
        fixed400, _ = fixed_length_distance(answer, 400, lambda text, stratum=stratum: style_distance(text, profiles[stratum]["style"]))
        item = {
            "arm": draft["arm"],
            "prompt_id": draft["prompt_id"],
            "group_id": draft["group_id"],
            "stratum": stratum,
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "words": len(answer.split()),
            "sentence_final": bool(sentence_final(answer)),
            "full_style": style_distance(answer, profiles[stratum]["style"]),
            "fixed_200_style": fixed200,
            "fixed_400_style": fixed400,
            "perspective": style_distance(answer, profiles[stratum]["perspective"]),
            "topic_coverage": suite.topic_coverage(draft.get("title") or "", answer),
            "repetition": suite.repetition(answer),
            "local_coherence": local_coherence(answer),
            "citation_artifact": bool(artifact),
            "tco": flags["tco"],
            "pic_twitter": flags["pic_twitter"],
            "http_url": flags["http_url"],
            "source_8grams": len(suite.grams(answer) & suite.grams(source)),
        }
        rows.append(item)
        by_key[(item["arm"], item["prompt_id"])] = item
    paired = []
    for prompt in sample:
        left = by_key.get(("base", prompt["prompt_id"]))
        right = by_key.get(("checkpoint_250", prompt["prompt_id"]))
        if left is None or right is None:
            continue

        def gap(name: str, left=left, right=right):
            if left[name] is None or right[name] is None:
                return None
            return right[name] - left[name]

        paired.append({
            "prompt_id": prompt["prompt_id"],
            "group_id": prompt["group_id"],
            "stratum": prompt["stratum"],
            "full_style": gap("full_style"),
            "fixed_200_style": gap("fixed_200_style"),
            "fixed_400_style": gap("fixed_400_style"),
            "perspective": gap("perspective"),
            "topic_coverage": gap("topic_coverage"),
            "repetition": gap("repetition"),
            "local_coherence": gap("local_coherence"),
            "tokens": gap("tokens"),
            "words": gap("words"),
            "sentence_final": int(right["sentence_final"]) - int(left["sentence_final"]),
            "citation_artifact": int(right["citation_artifact"]) - int(left["citation_artifact"]),
        })
    names = (
        "full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage",
        "repetition", "local_coherence", "tokens", "words", "sentence_final", "citation_artifact",
    )
    comparisons = {}
    for stratum in ("dear_saastr", "conventional", "pooled"):
        group = paired if stratum == "pooled" else [row for row in paired if row["stratum"] == stratum]
        comparisons[stratum] = {
            name: summarize_paired(
                [row[name] for row in group if row[name] is not None],
                [row["group_id"] for row in group if row[name] is not None],
                seed=298,
            )
            for name in names
        }
    summary = {}
    for stratum in ("dear_saastr", "conventional", "pooled"):
        summary[stratum] = {}
        for arm in ("base", "checkpoint_250"):
            items = [row for row in rows if row["arm"] == arm and (stratum == "pooled" or row["stratum"] == stratum)]
            summary[stratum][arm] = {
                "n": len(items),
                "eos": sum(row["stop_reason"] == "eos" for row in items),
                "length_stop": sum(row["stop_reason"] == "length" for row in items),
                "sentence_final": sum(row["sentence_final"] for row in items),
                "mean_tokens": suite.mean(row["tokens"] for row in items),
                "mean_words": suite.mean(row["words"] for row in items),
                "mean_full_style": suite.mean(row["full_style"] for row in items),
                "mean_fixed_200_style": suite.mean(row["fixed_200_style"] for row in items),
                "mean_fixed_400_style": suite.mean(row["fixed_400_style"] for row in items),
                "fixed_200_n": sum(row["fixed_200_style"] is not None for row in items),
                "fixed_400_n": sum(row["fixed_400_style"] is not None for row in items),
                "mean_perspective": suite.mean(row["perspective"] for row in items),
                "mean_topic_coverage": suite.mean(row["topic_coverage"] for row in items),
                "mean_repetition": suite.mean(row["repetition"] for row in items),
                "mean_local_coherence": suite.mean(row["local_coherence"] for row in items),
                "citation_drafts": sum(row["citation_artifact"] for row in items),
                "tco": sum(row["tco"] for row in items),
                "pic_twitter": sum(row["pic_twitter"] for row in items),
                "http_url": sum(row["http_url"] for row in items),
            }
    report = {
        "direction": "checkpoint_250 minus base",
        "cluster": "group_id",
        "seed": 298,
        "local_coherence": "adjacent-sentence content-word Jaccard, not argument consistency",
        "reference_counts": {stratum: profiles[stratum]["n"] for stratum in profiles},
        "drafts": len(rows),
        "summary": summary,
        "paired": comparisons,
        "draft_rows": rows,
    }
    destination = EXP / "metrics" / "final_scores.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"drafts": len(rows), "references": report["reference_counts"], "pooled_style": comparisons["pooled"]["full_style"]}, indent=2))


if __name__ == "__main__":
    main()
