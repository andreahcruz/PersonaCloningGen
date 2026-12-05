"""Compare original base rejections with the frozen paraphrases. Does not rewrite pairs."""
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

from host_finetune.relabel_continuations import sentence_final
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
)
from transformers import AutoTokenizer

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ORIGINAL = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
MAX_LENGTH = 896
STOP = {
    "about", "after", "again", "also", "because", "been", "before", "being", "between",
    "could", "does", "from", "have", "into", "just", "more", "most", "only", "other",
    "over", "some", "than", "that", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "very", "what", "when", "where", "which", "while",
    "with", "would", "your",
}
WORD = re.compile(r"[a-z]{4,}")
DIGIT = re.compile(r"\d+")
SENT = re.compile(r"[.!?]+")


def content_words(text: str) -> set[str]:
    return {word for word in WORD.findall(text.lower()) if word not in STOP}


def overlap(left: set[str], right: set[str]) -> float | None:
    if not left:
        return None
    return len(left & right) / len(left)


def cosine(left: set[str], right: set[str]) -> float | None:
    if not left or not right:
        return None
    shared = len(left & right)
    return shared / ((len(left) * len(right)) ** 0.5)


def sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENT.split(text) if part.strip()]
    return parts


def pack(tokenizer, prompt: str, answer: str) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    room = MAX_LENGTH - len(prompt_ids)
    full = len(answer_ids)
    kept = answer_ids[:room]
    return {
        "completion_tokens": len(kept),
        "truncated": full > len(kept),
        "ends_with_eos": bool(kept) and kept[-1] == tokenizer.eos_token_id,
        "completion_sha256": __import__("hashlib").sha256(json.dumps(kept).encode("utf-8")).hexdigest(),
    }


def side(text: str, span: str, title: str, style, perspective, tokenizer, prompt: str) -> dict:
    packed = pack(tokenizer, prompt, text)
    words = sentences(text)
    lengths = [len(part.split()) for part in words]
    span_content = content_words(span)
    text_content = content_words(text)
    span_digits = set(DIGIT.findall(span.replace(",", "")))
    text_digits = set(DIGIT.findall(text.replace(",", "")))
    return {
        "words": len(text.split()),
        "completion_tokens": packed["completion_tokens"],
        "truncated": packed["truncated"],
        "supervised_ends_with_eos": packed["ends_with_eos"],
        "content_word_recall": overlap(span_content, text_content),
        "content_word_cosine": cosine(span_content, text_content),
        "style_distance": style_distance(text, style),
        "perspective_distance": style_distance(text, perspective),
        "topic_coverage": suite.topic_coverage(title, text),
        "digit_recall": overlap(span_digits, text_digits) if span_digits else None,
        "span_digit_count": len(span_digits),
        "mean_sentence_words": sum(lengths) / len(lengths) if lengths else None,
        "sentence_count": len(lengths),
        "short_sentence_share": sum(length < 6 for length in lengths) / len(lengths) if lengths else None,
        "sentence_final": bool(sentence_final(text)),
        "eightgram_jaccard": (
            len(suite.grams(span) & suite.grams(text)) / len(suite.grams(span) | suite.grams(text))
            if (suite.grams(span) or suite.grams(text)) else None
        ),
    }


def main() -> None:
    pairs = [json.loads(line) for line in (EXP / "raw" / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    original = {row["id"]: row for row in (json.loads(line) for line in ORIGINAL.read_text(encoding="utf-8").splitlines() if line.strip())}
    spans = {row["id"]: row for row in (json.loads(line) for line in (EXP / "raw" / "supervised_spans.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    span_meta = {row["id"]: row for row in json.loads((EXP / "metrics" / "supervised_spans.json").read_text(encoding="utf-8"))}
    paraphrase_log = {row["id"]: row for row in json.loads((EXP / "metrics" / "paraphrase_log.json").read_text(encoding="utf-8"))}
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    rows = []
    for pair in pairs:
        row_id = pair["id"]
        if pair["chosen"] != original[row_id]["chosen"]:
            raise SystemExit(f"chosen text changed for {row_id}")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": pair["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen_pack = pack(tokenizer, prompt, pair["chosen"])
        if chosen_pack["completion_sha256"] != span_meta[row_id]["completion_sha256"]:
            raise SystemExit(f"chosen token sequence changed for {row_id}")
        span = spans[row_id]["span"]
        rows.append({
            "id": row_id,
            "chosen_truncated": span_meta[row_id]["chosen_truncated"],
            "chosen_supervised_eos": span_meta[row_id]["chosen_ends_with_eos_in_span"],
            "span_retokenizes": span_meta[row_id]["span_retokenizes"],
            "span_words": span_meta[row_id]["span_words"],
            "span": side(span, span, pair["title"], style, perspective, tokenizer, prompt),
            "original_rejected": side(original[row_id]["rejected"], span, pair["title"], style, perspective, tokenizer, prompt),
            "paraphrase": side(pair["rejected"], span, pair["title"], style, perspective, tokenizer, prompt),
            "paraphrase_generation": paraphrase_log[row_id],
            "unsuccessful_paraphrase": pair["unsuccessful_paraphrase"],
        })
    (EXP / "metrics" / "pair_quality.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("quality_rows", len(rows), "unsuccessful", sum(row["unsuccessful_paraphrase"] for row in rows), flush=True)


if __name__ == "__main__":
    main()
