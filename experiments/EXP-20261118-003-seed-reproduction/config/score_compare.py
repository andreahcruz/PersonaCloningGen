"""Score the frozen multi-format suite. Does not generate."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
import sys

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
FILES = {
    "blog": ROOT / "data/cleaned/jasonlemkin_blog.jsonl",
    "linkedin": ROOT / "data/jasonlemkinlinkedin.jsonl",
    "x": ROOT / "data/jasonlk_originals.jsonl",
}
STOP = {"a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "your", "you", "is", "are", "what", "how", "why"}
GAPS = (
    "style", "fixed_200_style", "perspective", "topic_coverage", "words", "sentence_final",
    "citation", "source_8grams", "repetition", "first_person", "numbers_not_in_title", "format_ok",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", (text or "").lower())


def grams(text: str) -> set[str]:
    tokens = words(text)
    return {" ".join(tokens[index:index + 8]) for index in range(max(0, len(tokens) - 7))}


def repetition(text: str) -> float:
    tokens = (text or "").lower().split()
    if len(tokens) < 24:
        return 0.0
    spans = [" ".join(tokens[index:index + 8]) for index in range(len(tokens) - 7)]
    counts: dict[str, int] = {}
    for span in spans:
        counts[span] = counts.get(span, 0) + 1
    return sum(count - 1 for count in counts.values() if count > 1) / len(spans)


def topic_coverage(title: str, answer: str) -> float | None:
    wanted = [token for token in words(title) if len(token) > 3 and token not in STOP]
    if len(wanted) < 3:
        return None
    body = set(words(answer))
    return sum(token in body for token in wanted) / len(wanted)


def mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def body_at(path: Path, line_number: int) -> str:
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index == line_number:
                row = json.loads(line)
                return row.get("content") or row.get("text") or ""
    raise RuntimeError(f"missing line {line_number} in {path.name}")


def main() -> None:
    prompts = read_jsonl(EXP / "FROZEN_EVAL_PROMPTS.jsonl")
    drafts = read_jsonl(EXP / "raw" / "generations.jsonl")
    ledger = read_jsonl(LEDGER)
    prompt_ids = {row["source_id"] for row in prompts}
    train_ids = {row["source_document_id"] for row in read_jsonl(EXP / "FROZEN_EXECUTION_TRAIN.jsonl")}
    line_of = {row["id"]: row for row in ledger}
    bodies = {}
    for row in prompts:
        source = line_of[row["source_id"]]
        bodies[row["source_id"]] = body_at(FILES[row["medium"]], int(source["source_line"]))
    profiles = {}
    for medium in ("blog", "linkedin", "x"):
        grouped = {"all": []}
        for row in ledger:
            if row.get("source") != medium or row.get("split") != "validation" or row.get("disposition") != "admitted":
                continue
            if row["id"] in prompt_ids or row["id"] in train_ids or not row.get("source_line"):
                continue
            text = body_at(FILES[medium], int(row["source_line"]))
            if medium == "blog":
                title = row.get("title") or ""
                kind = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
                grouped.setdefault(kind, []).append(text)
            grouped["all"].append(text)
        profiles[medium] = {}
        keys = ("dear_saastr", "conventional") if medium == "blog" else ("all",)
        for key in keys:
            texts = grouped.get(key) or grouped["all"]
            profiles[medium][key] = {
                "style": reference_profile(texts, STYLE_FEATURE_NAMES),
                "perspective": reference_profile(texts, PERSPECTIVE_FEATURE_NAMES),
                "n": len(texts),
            }
    by_key = {}
    rows = []
    for draft in drafts:
        answer = draft["answer"]
        medium = draft["medium"]
        stratum = draft["stratum"] if medium == "blog" else "all"
        source = bodies[draft["source_id"]]
        source_lower = source.lower()
        answer_lower = answer.lower()
        artifact = (
            ("t.co/" in answer_lower and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer_lower and "pic.twitter.com" not in source_lower)
            or (("http://" in answer_lower or "https://" in answer_lower) and "http://" not in source_lower and "https://" not in source_lower)
        )
        profile = profiles[medium][stratum]
        fixed, _excerpt = fixed_length_distance(answer, 200, lambda text: style_distance(text, profile["style"]))
        numbers = set(re.findall(r"\d+(?:\.\d+)?%?", answer)) - set(re.findall(r"\d+(?:\.\d+)?%?", draft.get("title") or ""))
        if medium == "blog":
            format_ok = answer_lower.startswith("dear saastr") if stratum == "dear_saastr" else not answer_lower.startswith("dear saastr")
        elif medium == "x":
            format_ok = "\n\n" not in answer.strip() and len(answer.split()) <= 80
        else:
            format_ok = not answer_lower.startswith("dear saastr") and len(answer.split()) <= 400
        item = {
            "arm": draft["arm"],
            "prompt_id": draft["prompt_id"],
            "medium": medium,
            "stratum": draft["stratum"],
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "words": len(answer.split()),
            "sentence_final": bool(sentence_final(answer)),
            "format_ok": bool(format_ok),
            "full_style": style_distance(answer, profile["style"]),
            "fixed_200_style": fixed,
            "perspective": style_distance(answer, profile["perspective"]),
            "topic_coverage": topic_coverage(draft.get("title") or "", answer),
            "repetition": repetition(answer),
            "source_8grams": len(grams(answer) & grams(source)),
            "first_person": len(re.findall(r"\b(I|I've|I'm|my|we|our)\b", answer)),
            "numbers_not_in_title": len(numbers),
            "citation_artifact": bool(artifact),
        }
        rows.append(item)
        by_key[(item["arm"], item["prompt_id"])] = item
    paired_rows = []
    for prompt in prompts:
        left = by_key.get(("checkpoint_250", prompt["prompt_id"]))
        right = by_key.get(("seed_43", prompt["prompt_id"]))
        if left is None or right is None:
            continue

        def gap(name: str, left=left, right=right):
            if left[name] is None or right[name] is None:
                return None
            return right[name] - left[name]

        paired_rows.append({
            "prompt_id": prompt["prompt_id"],
            "medium": prompt["medium"],
            "style": gap("full_style"),
            "fixed_200_style": gap("fixed_200_style"),
            "perspective": gap("perspective"),
            "topic_coverage": gap("topic_coverage"),
            "words": gap("words"),
            "sentence_final": int(right["sentence_final"]) - int(left["sentence_final"]),
            "citation": int(right["citation_artifact"]) - int(left["citation_artifact"]),
            "source_8grams": gap("source_8grams"),
            "repetition": gap("repetition"),
            "first_person": gap("first_person"),
            "numbers_not_in_title": gap("numbers_not_in_title"),
            "format_ok": int(right["format_ok"]) - int(left["format_ok"]),
        })
    comparisons = {}
    for medium in ("blog", "linkedin", "x", "pooled"):
        group = paired_rows if medium == "pooled" else [row for row in paired_rows if row["medium"] == medium]
        comparisons[medium] = {
            name: summarize_paired([row[name] for row in group if row[name] is not None], seed=298)
            for name in GAPS
        }
    summary = {}
    for medium in ("blog", "linkedin", "x"):
        summary[medium] = {}
        for arm in ("checkpoint_250", "seed_43"):
            items = [row for row in rows if row["medium"] == medium and row["arm"] == arm]
            summary[medium][arm] = {
                "n": len(items),
                "eos": sum(row["stop_reason"] == "eos" for row in items),
                "sentence_final": sum(row["sentence_final"] for row in items),
                "format_ok": sum(row["format_ok"] for row in items),
                "mean_words": mean(row["words"] for row in items),
                "mean_style": mean(row["full_style"] for row in items),
                "mean_fixed_200_style": mean(row["fixed_200_style"] for row in items),
                "mean_perspective": mean(row["perspective"] for row in items),
                "mean_topic": mean(row["topic_coverage"] for row in items),
                "citation_drafts": sum(row["citation_artifact"] for row in items),
                "source_copy_drafts": sum(row["source_8grams"] > 0 for row in items),
                "mean_repetition": mean(row["repetition"] for row in items),
                "mean_first_person": mean(row["first_person"] for row in items),
                "mean_numbers": mean(row["numbers_not_in_title"] for row in items),
            }
    report = {
        "reference_counts": {medium: {key: value["n"] for key, value in profiles[medium].items()} for medium in profiles},
        "summary": summary,
        "paired_seed43_minus_checkpoint250": comparisons,
        "rows": rows,
    }
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / "multiformat_scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (EXP / "PAIRED_GENERATIONS.jsonl").open("w", encoding="utf-8") as handle:
        by_draft = {(row["arm"], row["prompt_id"]): row for row in drafts}
        for prompt in prompts:
            left = by_draft.get(("checkpoint_250", prompt["prompt_id"]))
            right = by_draft.get(("seed_43", prompt["prompt_id"]))
            handle.write(json.dumps({
                "prompt_id": prompt["prompt_id"],
                "medium": prompt["medium"],
                "instruction": prompt["instruction"],
                "seed": prompt["seed"],
                "checkpoint_250": left["answer"] if left else None,
                "seed_43": right["answer"] if right else None,
                "checkpoint_250_stop": left.get("stop_reason") if left else None,
                "seed_43_stop": right.get("stop_reason") if right else None,
            }, ensure_ascii=False) + "\n")
    print(json.dumps({"paired": len(paired_rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
