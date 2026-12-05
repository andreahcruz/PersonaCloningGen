"""Score the checkpoint-rejection adapter against the preserved base-rejection run."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261124-001-authentic-dpo/metrics/scored.jsonl"
sys.path.insert(0, str(ROOT))
SUITE_PATH = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
spec = importlib.util.spec_from_file_location("blog_score_suite", SUITE_PATH)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
from eval_tools.bootstrap_ci import summarize_paired
from eval_tools.voice_fixed import fixed_length_distance
from host_finetune.relabel_continuations import sentence_final
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
)

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DIGIT_RE = re.compile(r"\d+")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    scored = []
    seen = set()
    for draft in read_jsonl(EXP / "raw" / "generations.jsonl"):
        if draft["prompt_id"] in seen:
            continue
        seen.add(draft["prompt_id"])
        answer = draft["answer"]
        source = cleaned[line_of[draft["source_id"]]].get("content") or ""
        source_lower = source.lower()
        answer_lower = answer.lower()
        artifact = (
            ("t.co/" in answer_lower and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer_lower and "pic.twitter.com" not in source_lower)
            or (("http://" in answer_lower or "https://" in answer_lower) and "http://" not in source_lower and "https://" not in source_lower)
        )
        fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
        fixed400, _ = fixed_length_distance(answer, 400, lambda text: style_distance(text, style))
        title_digits = set(DIGIT_RE.findall(draft["title"].replace(",", "")))
        scored.append({
            "arm": "dpo_checkpoint_rejected", "prompt_id": draft["prompt_id"], "words": len(answer.split()),
            "sentence_final": bool(sentence_final(answer)), "full_style": style_distance(answer, style),
            "fixed_200_style": fixed200, "fixed_400_style": fixed400,
            "perspective": style_distance(answer, perspective),
            "topic_coverage": suite.topic_coverage(draft["title"], answer),
            "repetition": suite.repetition(answer),
            "source_8grams": len(suite.grams(answer) & suite.grams(source)),
            "citation_artifact": bool(artifact),
            "new_digit_count": len(set(DIGIT_RE.findall(answer.replace(",", ""))) - title_digits),
        })
    for row in read_jsonl(PRIOR):
        if row["arm"] in {"dpo", "sft", "E_checkpoint250"}:
            scored.append(row)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["prompt_id"]): row for row in scored}
    metrics = ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "repetition", "source_8grams", "new_digit_count")
    report = {}
    ids = sorted(seen)
    for left, right in (
        ("dpo_checkpoint_rejected", "dpo"),
        ("dpo_checkpoint_rejected", "E_checkpoint250"),
        ("dpo_checkpoint_rejected", "sft"),
    ):
        report[f"{left}_minus_{right}"] = {}
        for metric in metrics:
            diffs = []
            for prompt_id in ids:
                a, b = by.get((left, prompt_id)), by.get((right, prompt_id))
                if a and b and a.get(metric) is not None and b.get(metric) is not None:
                    diffs.append(a[metric] - b[metric])
            report[f"{left}_minus_{right}"][metric] = summarize_paired(diffs, seed=298)
    (EXP / "metrics" / "paired.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("scored", len(seen))


if __name__ == "__main__":
    main()
