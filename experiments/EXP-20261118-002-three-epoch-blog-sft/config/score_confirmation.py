"""Score generated drafts against checkpoint 250. Does not generate."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "your", "you", "is", "are", "what", "how", "why"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", (text or "").lower())


def grams(text: str) -> set[str]:
    tokens = words(text)
    return {" ".join(tokens[index:index + 8]) for index in range(len(tokens) - 7)}


def repetition(text: str) -> float:
    tokens = (text or "").lower().split()
    if len(tokens) < 24:
        return 0.0
    spans = [" ".join(tokens[index:index + 8]) for index in range(len(tokens) - 7)]
    counts: dict[str, int] = {}
    for span in spans:
        counts[span] = counts.get(span, 0) + 1
    return sum(count - 1 for count in counts.values() if count > 1) / len(spans)


def citation_flags(text: str) -> dict:
    return {
        "tco": len(re.findall(r"t\.co/", text or "", flags=re.I)),
        "pic_twitter": len(re.findall(r"pic\.twitter\.com", text or "", flags=re.I)),
        "http_url": len(re.findall(r"https?://", text or "", flags=re.I)),
    }


def topic_coverage(title: str, answer: str) -> float | None:
    wanted = [token for token in words(title) if len(token) > 3 and token not in STOP]
    if not wanted:
        return None
    body = set(words(answer))
    return sum(token in body for token in wanted) / len(wanted)


def mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def main() -> None:
    split = "confirmation"
    sample = read_jsonl(ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl")
    drafts = read_jsonl(EXP / "raw" / "confirmation_generations.jsonl")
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
        flags = citation_flags(answer)
        absent = {name: count for name, count in flags.items() if count and name not in source.lower()}
        # An artifact counts only when the same string is absent from the prompted article.
        source_lower = source.lower()
        artifact = (
            ("t.co/" in answer.lower() and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer.lower() and "pic.twitter.com" not in source_lower)
            or ("http://" in answer.lower() or "https://" in answer.lower()) and ("http://" not in source_lower and "https://" not in source_lower)
        )
        fixed, _excerpt = fixed_length_distance(answer, 200, lambda text: style_distance(text, profiles[stratum]["style"]))
        numbers = set(re.findall(r"\d+(?:\.\d+)?%?", answer)) - set(re.findall(r"\d+(?:\.\d+)?%?", draft.get("title") or ""))
        item = {
            "arm": draft["arm"],
            "prompt_id": draft["prompt_id"],
            "stratum": stratum,
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "words": len(answer.split()),
            "paragraphs": len([part for part in re.split(r"\n\s*\n", answer) if part.strip()]),
            "sentence_final": bool(sentence_final(answer)),
            "dear_open": answer.lower().startswith("dear saastr"),
            "full_style": style_distance(answer, profiles[stratum]["style"]),
            "fixed_200_style": fixed,
            "perspective": style_distance(answer, profiles[stratum]["perspective"]),
            "topic_coverage": topic_coverage(draft.get("title") or "", answer),
            "repetition": repetition(answer),
            "source_8grams": len(grams(answer) & grams(source)),
            "first_person": len(re.findall(r"\b(I|I've|I'm|my|we|our)\b", answer)),
            "numbers_not_in_title": len(numbers),
            "citation_artifact": bool(artifact),
            "tco": flags["tco"],
            "pic_twitter": flags["pic_twitter"],
            "http_url": flags["http_url"],
        }
        rows.append(item)
        by_key[(item["arm"], item["prompt_id"])] = item
    arms = sorted({row["arm"] for row in rows if row["arm"] != "checkpoint_250"})
    comparisons = {}
    for arm in arms:
        paired = []
        for prompt in sample:
            left = by_key.get(("checkpoint_250", prompt["prompt_id"]))
            right = by_key.get((arm, prompt["prompt_id"]))
            if left is None or right is None:
                continue

            def gap(name: str, left=left, right=right):
                if left[name] is None or right[name] is None:
                    return None
                return right[name] - left[name]

            paired.append({
                "prompt_id": prompt["prompt_id"],
                "stratum": prompt["stratum"],
                "style": gap("full_style"),
                "fixed_200_style": gap("fixed_200_style"),
                "perspective": gap("perspective"),
                "topic_coverage": gap("topic_coverage"),
                "words": gap("words"),
                "paragraphs": gap("paragraphs"),
                "sentence_final": int(right["sentence_final"]) - int(left["sentence_final"]),
                "citation": int(right["citation_artifact"]) - int(left["citation_artifact"]),
                "source_8grams": gap("source_8grams"),
                "repetition": gap("repetition"),
                "first_person": gap("first_person"),
                "numbers_not_in_title": gap("numbers_not_in_title"),
            })
        comparisons[arm] = {}
        for stratum in ("dear_saastr", "conventional", "pooled"):
            group = paired if stratum == "pooled" else [row for row in paired if row["stratum"] == stratum]
            comparisons[arm][stratum] = {
                name: summarize_paired([row[name] for row in group if row[name] is not None], seed=298)
                for name in ("style", "fixed_200_style", "perspective", "topic_coverage", "words", "paragraphs", "sentence_final", "citation", "source_8grams", "repetition", "first_person", "numbers_not_in_title")
            }
    arm_summary = {}
    for stratum in ("dear_saastr", "conventional"):
        arm_summary[stratum] = {}
        for arm in ["checkpoint_250", *arms]:
            items = [row for row in rows if row["stratum"] == stratum and row["arm"] == arm]
            arm_summary[stratum][arm] = {
                "n": len(items),
                "eos": sum(row["stop_reason"] == "eos" for row in items),
                "sentence_final": sum(row["sentence_final"] for row in items),
                "dear_open": sum(row["dear_open"] for row in items),
                "mean_words": mean(row["words"] for row in items),
                "mean_tokens": mean(row["tokens"] for row in items),
                "mean_full_style": mean(row["full_style"] for row in items),
                "mean_fixed_200_style": mean(row["fixed_200_style"] for row in items),
                "mean_perspective": mean(row["perspective"] for row in items),
                "mean_topic_coverage": mean(row["topic_coverage"] for row in items),
                "mean_paragraphs": mean(row["paragraphs"] for row in items),
                "mean_repetition": mean(row["repetition"] for row in items),
                "citation_drafts": sum(row["citation_artifact"] for row in items),
                "source_copy_drafts": sum(row["source_8grams"] > 0 for row in items),
                "mean_first_person": mean(row["first_person"] for row in items),
                "mean_numbers_not_in_title": mean(row["numbers_not_in_title"] for row in items),
            }
    report = {
        "split": split,
        "reference_counts": {stratum: profiles[stratum]["n"] for stratum in profiles},
        "drafts": len(rows),
        "arms": arm_summary,
        "paired_minus_checkpoint_250": comparisons,
        "draft_rows": rows,
    }
    (EXP / "metrics" / "confirmation_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": split, "drafts": len(rows), "references": report["reference_counts"], "arms": list(comparisons)}, indent=2))


if __name__ == "__main__":
    main()
