"""Score the full-length screen with the unchanged October functions."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SUITE_PATH = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
spec = importlib.util.spec_from_file_location("blog_score_suite", SUITE_PATH)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)

from eval_tools.bootstrap_ci import summarize_paired
from eval_tools.voice_fixed import fixed_length_distance
from host_finetune.relabel_continuations import sentence_final
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
    style_distance,
)

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DIGIT_RE = re.compile(r"\d+")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    drafts = read_jsonl(EXP / "raw" / "generations.jsonl")
    unique = {}
    for draft in drafts:
        unique.setdefault((draft["arm"], draft["prompt_id"]), draft)
    drafts = list(unique.values())
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    scored = []
    for draft in drafts:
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
            "arm": draft["arm"],
            "prompt_id": draft["prompt_id"],
            "words": len(answer.split()),
            "tokens": draft.get("generated_tokens"),
            "hook_calls": draft.get("hook_calls"),
            "sentence_final": bool(sentence_final(answer)),
            "full_style": style_distance(answer, style),
            "fixed_200_style": fixed200,
            "fixed_400_style": fixed400,
            "perspective": style_distance(answer, perspective),
            "topic_coverage": suite.topic_coverage(draft["title"], answer),
            "repetition": suite.repetition(answer),
            "source_8grams": len(suite.grams(answer) & suite.grams(source)),
            "citation_artifact": bool(artifact),
            "new_digit_count": len(set(DIGIT_RE.findall(answer.replace(",", ""))) - title_digits),
        })
    prior = ROOT / "experiments/EXP-20261123-008-editors-full-screen/metrics/scored.jsonl"
    for row in read_jsonl(prior):
        if row["arm"] in {"A_base", "E_checkpoint250"}:
            scored.append(row)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["prompt_id"]): row for row in scored}
    metrics = ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "repetition", "source_8grams", "new_digit_count")
    contrasts = (
        ("D_editors", "C_style"),
        ("D_editors", "R_random"),
        ("R_random", "C_style"),
        ("D_editors", "E_checkpoint250"),
        ("C_style", "E_checkpoint250"),
        ("B_deflation", "A_base"),
    )
    report = {}
    ids = sorted({row["prompt_id"] for row in scored})
    for left, right in contrasts:
        report[f"{left}_minus_{right}"] = {}
        for metric in metrics:
            diffs = []
            for prompt_id in ids:
                a = by.get((left, prompt_id))
                b = by.get((right, prompt_id))
                if not a or not b or a[metric] is None or b[metric] is None:
                    continue
                diffs.append(a[metric] - b[metric])
            report[f"{left}_minus_{right}"][metric] = summarize_paired(diffs, seed=298)
    means = {}
    for arm in sorted({row["arm"] for row in scored}):
        items = [row for row in scored if row["arm"] == arm]
        means[arm] = {}
        for metric in (*metrics, "sentence_final", "citation_artifact"):
            values = [row[metric] for row in items if row[metric] is not None]
            means[arm][metric] = None if not values else sum(values) / len(values)
            means[arm][f"{metric}_n"] = len(values)
        means[arm]["n"] = len(items)
        means[arm]["hook_calls"] = sum(row["hook_calls"] or 0 for row in items)
    payload = {"means": means, "paired": report}
    (EXP / "metrics" / "paired.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for arm, item in means.items():
        print(arm, "n", item["n"], "style", round(item["full_style"], 3), "perspective", round(item["perspective"], 3), "words", round(item["words"], 1))


if __name__ == "__main__":
    main()
