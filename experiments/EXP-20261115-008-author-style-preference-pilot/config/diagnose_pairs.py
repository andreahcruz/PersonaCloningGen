"""Heuristic checks for whether an authentic-versus-generated pair is a style preference.

These checks are not human preference labels and are not October evaluator scores.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from host_finetune.relabel_continuations import sentence_final

OUT = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
SELECTION = OUT / "raw" / "selection.json"
GENERATIONS = OUT / "raw" / "generations.jsonl"
PAIRS = OUT / "PREFERENCE_PAIR_PILOT.jsonl"
SUMMARY = OUT / "metrics" / "pair_diagnostics.json"

STOP = {
    "about", "after", "again", "against", "from", "have", "into", "just", "more", "than",
    "that", "them", "then", "this", "what", "when", "with", "your", "saas", "saastr",
    "dear", "blog", "post", "jason", "lemkin", "complete", "style",
}
WORD_RE = re.compile(r"[A-Za-z0-9$%]+(?:[.'’-][A-Za-z0-9$%]+)*")
NUMBER_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def words(text: str) -> list[str]:
    return [match.group(0).casefold() for match in WORD_RE.finditer(text or "")]


def ngrams(tokens: list[str], size: int) -> set[tuple[str, ...]]:
    if len(tokens) < size:
        return set()
    return {tuple(tokens[index:index + size]) for index in range(len(tokens) - size + 1)}


def longest_shared_run(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    best = 0
    low, high = 8, min(80, len(left), len(right))
    right_counts = Counter(tuple(right[index:index + 8]) for index in range(max(0, len(right) - 7)))
    if not any(tuple(left[index:index + 8]) in right_counts for index in range(max(0, len(left) - 7))):
        # Still search shorter runs below the copy threshold.
        high = 7
        low = 1
    while low <= high:
        size = (low + high) // 2
        right_set = {tuple(right[index:index + size]) for index in range(len(right) - size + 1)}
        if any(tuple(left[index:index + size]) in right_set for index in range(len(left) - size + 1)):
            best = size
            low = size + 1
        else:
            high = size - 1
    return best


def content_words(title: str) -> list[str]:
    found = []
    for token in words(title):
        if len(token) > 3 and token not in STOP:
            found.append(token)
    return found


def coverage(needles: list[str], text: str) -> float | None:
    if not needles:
        return None
    haystack = set(words(text))
    return sum(token in haystack for token in needles) / len(needles)


def numbers(text: str) -> set[str]:
    found = set()
    for match in NUMBER_RE.finditer(text or ""):
        token = match.group(0).replace(",", "")
        if token not in {"1", "2", "3"}:
            found.add(token)
    found.update(YEAR_RE.findall(text or ""))
    return found


def style_features(text: str) -> dict:
    tokens = words(text)
    count = max(1, len(tokens))
    sentences = max(1, len(re.findall(r"[.!?]", text or "")))
    return {
        "opening": " ".join(tokens[:12]),
        "first_person_per_100": round(100 * sum(token in {"i", "i'm", "i've", "i'd", "my", "we", "our"} for token in tokens) / count, 2),
        "questions": (text or "").count("?"),
        "so_i": len(re.findall(r"(?i)\bso i\b", text or "")),
        "em_dash": (text or "").count("—") + (text or "").count("--"),
        "mean_sentence_words": round(count / sentences, 1),
    }


def classify(checks: dict) -> tuple[str, list[str]]:
    reasons = []
    if checks["title_coverage_full"] is None or checks["title_coverage_full"] < 0.34:
        reasons.append("topic_coverage_below_0.34")
    if not (0.45 <= checks["word_ratio"] <= 2.2):
        reasons.append("length_ratio_outside_0.45_2.2")
    if not checks["generated_sentence_final"] or checks["stop_reason"] == "length":
        reasons.append("generation_not_naturally_complete")
    if checks["longest_shared_word_run"] >= 20 or checks["eight_gram_rate"] >= 0.08:
        reasons.append("verbatim_or_near_copy")
    if reasons:
        return "unsuitable", reasons
    if checks["title_coverage_full"] < 0.60:
        reasons.append("topic_coverage_below_0.60")
    if not (0.67 <= checks["word_ratio"] <= 1.50):
        reasons.append("length_ratio_outside_0.67_1.50")
    if checks["longest_shared_word_run"] >= 12 or checks["eight_gram_rate"] >= 0.02:
        reasons.append("shared_phrasing_above_background")
    if checks["factual_divergence"]:
        reasons.append("numeric_or_year_sets_diverge")
    if checks["generic_anecdote_opening"]:
        reasons.append("underspecified_anecdote_opening")
    if checks["detail_only_gap"]:
        reasons.append("difference_is_mainly_length_or_detail")
    if not checks["surface_voice_differs"]:
        reasons.append("surface_voice_features_do_not_differ")
    if reasons:
        return "questionable", reasons
    return "suitable", ["checks_passed_under_heuristic_thresholds"]


def diagnose(item: dict, generation: dict) -> dict:
    authentic = item["body"]
    generated = generation["answer"]
    auth_words = words(authentic)
    gen_words = words(generated)
    auth_numbers = numbers(authentic)
    gen_numbers = numbers(generated)
    shared_numbers = auth_numbers & gen_numbers
    eight = ngrams(auth_words, 8)
    eight_hit = len(eight & ngrams(gen_words, 8)) / len(eight) if eight else 0.0
    auth_style = style_features(authentic)
    gen_style = style_features(generated)
    word_ratio = (len(generated.split()) / len(authentic.split())) if authentic.split() else 0.0
    number_jaccard = (
        len(shared_numbers) / len(auth_numbers | gen_numbers)
        if auth_numbers or gen_numbers else None
    )
    factual_divergence = bool(len(auth_numbers) >= 4 and (number_jaccard or 0) < 0.15)
    density_auth = len(auth_numbers) / max(1, len(authentic.split()))
    density_gen = len(gen_numbers) / max(1, len(generated.split()))
    detail_only_gap = word_ratio < 0.67 or word_ratio > 1.5 or (
        density_auth > 0 and max(density_auth, density_gen) / min(density_auth, density_gen) > 2
    )
    title_needles = content_words(item["title"])
    opening_gap = auth_style["opening"] != gen_style["opening"]
    person_gap = abs(auth_style["first_person_per_100"] - gen_style["first_person_per_100"]) >= 1.5
    question_gap = abs(auth_style["questions"] - gen_style["questions"]) >= 2
    so_gap = auth_style["so_i"] != gen_style["so_i"]
    checks = {
        "title_content_words": title_needles,
        "title_coverage_full": None if not title_needles else round(coverage(title_needles, generated) or 0, 3),
        "title_coverage_opening": None if not title_needles else round(coverage(title_needles, " ".join(generated.split()[:250])) or 0, 3),
        "authentic_words": len(authentic.split()),
        "generated_words": len(generated.split()),
        "word_ratio": round(word_ratio, 3),
        "authentic_sentence_final": sentence_final(authentic),
        "generated_sentence_final": sentence_final(generated),
        "stop_reason": generation.get("stop_reason"),
        "early_eos": bool(generation.get("early_eos")),
        "generated_tokens_including_stop": generation.get("generated_tokens_including_stop"),
        "longest_shared_word_run": longest_shared_run(auth_words, gen_words),
        "eight_gram_rate": round(eight_hit, 4),
        "authentic_numeric_tokens": len(auth_numbers),
        "generated_numeric_tokens": len(gen_numbers),
        "shared_numeric_tokens": len(shared_numbers),
        "numeric_jaccard": None if number_jaccard is None else round(number_jaccard, 3),
        "factual_divergence": factual_divergence,
        "generic_anecdote_opening": generated.lstrip().lower().startswith("so i had") and "so i had" not in authentic[:80].lower(),
        "surface_voice_differs": bool(opening_gap or person_gap or question_gap or so_gap),
        "detail_only_gap": bool(detail_only_gap and not factual_divergence),
        "authentic_style": auth_style,
        "generated_style": gen_style,
        "perspective_judgment": "uncertain_not_measured",
        "human_validated": False,
        "october_scores_used": False,
    }
    label, reasons = classify(checks)
    checks["suitability"] = label
    checks["reasons"] = reasons
    checks["uncertainty"] = (
        "Surface overlap, length, completion, and numeric-token overlap are measured. "
        "Early end-of-sequence before half of the 2,008-token ceiling is recorded and is not "
        "treated as truncation when the draft ends on a sentence. Authorial perspective is not "
        "human-validated. A numeric mismatch can be a paraphrase rather than a false claim."
    )
    return checks


def main() -> None:
    selected = json.loads(SELECTION.read_text(encoding="utf-8"))["items"]
    bodies = {}
    wanted = {row["source_document_id"] for row in selected}
    for row in read_jsonl(ADMITTED):
        if row.get("id") in wanted:
            bodies[row["id"]] = row["body"]
    generations = {}
    for row in read_jsonl(GENERATIONS):
        generations[row["source_document_id"]] = row
    missing = [row["pair_id"] for row in selected if row["source_document_id"] not in generations]
    if missing:
        raise SystemExit(f"missing generations: {missing}")
    rows = []
    for item in selected:
        item = dict(item)
        item["body"] = bodies[item["source_document_id"]]
        if hashlib_body(item["body"]) != item["body_sha256"]:
            raise SystemExit(f"source body changed for {item['source_document_id']}")
        generation = generations[item["source_document_id"]]
        checks = diagnose(item, generation)
        rows.append({
            "pair_id": item["pair_id"],
            "source_document_id": item["source_document_id"],
            "group_id": item["group_id"],
            "split": item["split"],
            "source_line": item["source_line"],
            "source_url": item.get("source_url"),
            "title": item["title"],
            "title_class": item["title_class"],
            "length_tertile": item["length_tertile"],
            "checkpoint_250_complete_article": item["checkpoint_250_complete_article"],
            "prompt": item["prompt"],
            "authentic_text": item["body"],
            "authentic_sha256": item["body_sha256"],
            "generated_text": generation["answer"],
            "base_model_output": None,
            "base_model_output_reason": "no existing generation uses this exact contract prompt on the non-adapted base model",
            "generation": {
                "model": generation.get("base_model", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"),
                "adapter_sha256": generation.get("adapter_sha256"),
                "seed": generation.get("seed"),
                "temperature": generation.get("temperature", 0.7),
                "top_p": generation.get("top_p", 0.9),
                "repetition_penalty": generation.get("repetition_penalty", 1.15),
                "do_sample": True,
                "max_new_tokens": generation.get("max_new_tokens", 2008),
                "max_seq_length": generation.get("max_seq_length", 4096),
                "prompt_tokens": generation.get("prompt_tokens"),
                "retrieval": False,
                "generated_this_run": generation.get("generated_this_run"),
                "reused_from": generation.get("reused_from"),
                "latency_seconds": generation.get("latency_seconds"),
                "stop_reason": generation.get("stop_reason"),
            },
            "diagnostics": checks,
            "suitability": checks["suitability"],
            "preference_label": None,
            "preference_label_reason": "automated diagnostics are not a chosen or rejected training label",
        })
    PAIRS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    counts = Counter(row["suitability"] for row in rows)
    summary = {
        "n": len(rows),
        "suitability": dict(counts),
        "seen_by_checkpoint_250": sum(row["checkpoint_250_complete_article"] for row in rows),
        "generated_this_run": sum(bool(row["generation"]["generated_this_run"]) for row in rows),
        "reused": sum(bool(row["generation"]["reused_from"]) for row in rows),
        "base_model_matches": 0,
        "human_validated": False,
        "mean_word_ratio": round(sum(row["diagnostics"]["word_ratio"] for row in rows) / len(rows), 3),
        "median_longest_shared_word_run": sorted(row["diagnostics"]["longest_shared_word_run"] for row in rows)[len(rows) // 2],
        "factual_divergence": sum(row["diagnostics"]["factual_divergence"] for row in rows),
        "early_eos": sum(row["diagnostics"]["early_eos"] for row in rows),
        "length_stop": sum(row["diagnostics"]["stop_reason"] == "length" for row in rows),
        "pairs": [
            {
                "pair_id": row["pair_id"],
                "source_document_id": row["source_document_id"],
                "title": row["title"],
                "suitability": row["suitability"],
                "reasons": row["diagnostics"]["reasons"],
                "word_ratio": row["diagnostics"]["word_ratio"],
                "title_coverage_full": row["diagnostics"]["title_coverage_full"],
                "longest_shared_word_run": row["diagnostics"]["longest_shared_word_run"],
                "eight_gram_rate": row["diagnostics"]["eight_gram_rate"],
                "numeric_jaccard": row["diagnostics"]["numeric_jaccard"],
                "stop_reason": row["diagnostics"]["stop_reason"],
            }
            for row in rows
        ],
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"n": summary["n"], "suitability": summary["suitability"]}, indent=2))


def hashlib_body(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
