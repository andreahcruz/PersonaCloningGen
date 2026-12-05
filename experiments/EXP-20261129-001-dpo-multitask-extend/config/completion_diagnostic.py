"""High-confidence ending diagnostic. Not a training or promotion gate."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask"
PAIRS = OLD / "raw/pairs.jsonl"
GENERATIONS = [
    ("checkpoint_250", ROOT / "experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl"),
    ("original_dpo", ROOT / "experiments/EXP-20261127-001-dpo-direct-and-completion/raw/generations.jsonl"),
    ("blog_pass1", ROOT / "experiments/EXP-20261127-007-dpo-full-blog/raw/generations.jsonl"),
    ("blog_pass2", ROOT / "experiments/EXP-20261127-007-dpo-full-blog/raw/generations.jsonl"),
    ("multitask_pass1", OLD / "raw/generations.jsonl"),
    ("multitask_pass2", OLD / "raw/generations.jsonl"),
]
FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "but", "to", "of", "for", "with", "in", "on", "at", "from",
    "by", "as", "that", "which", "who", "if", "when", "because", "while", "into", "over",
    "after", "before", "about", "than", "then", "this", "these", "those", "your", "our", "their",
}
QUOTE_RE = re.compile(r"[\"“”]")


def classify(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    if len(QUOTE_RE.findall(stripped)) % 2 == 1:
        return "unclosed_quote"
    if stripped[-1] in ",:;":
        return "dangling_punctuation"
    if stripped.endswith(("—", "–", "-")):
        return "dangling_dash"
    last = stripped.split()[-1].strip("\"'“”()[]")
    if last.casefold() in FUNCTION_WORDS:
        return "dangling_function_word"
    if stripped[-1] in ".?!" or (len(stripped) > 1 and stripped[-1] in "\"'”)" and stripped[-2] in ".?!"):
        return "sentence_final_mark"
    return "abstain"


HIGH_CONFIDENCE = {"unclosed_quote", "dangling_punctuation", "dangling_dash", "dangling_function_word", "empty"}


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    articles = [row["chosen"] for row in read_jsonl(PAIRS) if row.get("task_key") == "blog|complete_article" and classify(row["chosen"]) == "sentence_final_mark"]
    calibration = articles[:20]
    validation = articles[20:40]
    unconventional = [row["chosen"] for row in read_jsonl(PAIRS) if row.get("task") == "complete_article" and classify(row["chosen"]) == "abstain"][:20]
    interrupted = []
    rng = random.Random(298)
    for text in validation:
        words = text.split()
        cut = max(12, len(words) // 3)
        interrupted.append(" ".join(words[:cut]) + ",")
    validation_report = {
        "authentic_sentence_final_flagged": sum(classify(text) in HIGH_CONFIDENCE for text in validation),
        "authentic_sentence_final_n": len(validation),
        "deliberate_interruptions_flagged": sum(classify(text) in HIGH_CONFIDENCE for text in interrupted),
        "deliberate_interruptions_n": len(interrupted),
        "unconventional_authentic_flagged": sum(classify(text) in HIGH_CONFIDENCE for text in unconventional),
        "unconventional_authentic_n": len(unconventional),
        "calibration_n_not_used_to_change_rules": len(calibration),
    }
    arms = {}
    for arm, path in GENERATIONS:
        labels = []
        for row in read_jsonl(path):
            if row.get("arm") != arm or not str(row.get("prompt_id", "")).startswith("development:"):
                continue
            labels.append({
                "prompt_id": row["prompt_id"],
                "class": classify(row.get("answer") or ""),
                "stop_reason": row.get("stop_reason"),
                "hit_max_new_tokens": row.get("hit_max_new_tokens"),
            })
        counts = {}
        for item in labels:
            counts[item["class"]] = counts.get(item["class"], 0) + 1
        arms[arm] = {"n": len(labels), "counts": counts, "high_confidence_incomplete": sum(item["class"] in HIGH_CONFIDENCE for item in labels)}
    report = {"validation": validation_report, "arms": arms, "gate": False, "rng_note": rng.random()}
    destination = Path(__file__).resolve().parents[1] / "metrics/completion_diagnostic.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
