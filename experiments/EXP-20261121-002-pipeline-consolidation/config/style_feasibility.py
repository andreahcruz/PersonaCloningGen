"""Bounded neutral-to-author pair check. Does not train.

Targets are verbatim train-owned sentences. One arm strips only leading
discourse markers. Another asks a local model to rewrite four passages.
Neither arm is cleared for training.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"
INCLUDED = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
DEAR = EXP / "raw" / "dear_saastr_question_titles.jsonl"
STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "that", "this",
    "is", "are", "was", "be", "it", "as", "at", "by", "from", "you", "your", "i", "we",
}
STARTER = re.compile(r"^(?:so|look|honestly|folks|listen|well|now),?\s+", re.I)
NUMBER = re.compile(r"\b\d[\d,.]*%?\b")
NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
QUAL = re.compile(r"\b(unless|except|only if|but|however|not|never|don't|do not)\b", re.I)
CAUSE = re.compile(r"\b(because|so that|if|when|until)\b", re.I)
SPEAKER = re.compile(r"(?m)^([A-Z][a-z]+ [A-Z][a-z]+):\s")
GUEST = re.compile(r"(?i)\b(?:guest post|guest author|guest article|transcript|interview with|fireside)\b")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+", re.sub(r"\s+", " ", text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", (text or "").lower())


def content_recall(source: str, target: str) -> float:
    needed = [token for token in words(target) if token not in STOP and len(token) > 3]
    if not needed:
        return 1.0
    have = set(words(source))
    return sum(token in have for token in needed) / len(needed)


def markers(pattern: re.Pattern, text: str) -> set[str]:
    return {match.group(0).lower() for match in pattern.finditer(text or "")}


def audit_pair(neutral: str, target: str, article: str) -> dict:
    target_numbers = set(NUMBER.findall(target))
    neutral_numbers = set(NUMBER.findall(neutral))
    target_names = set(NAME.findall(target))
    neutral_names = set(NAME.findall(neutral))
    checks = {
        "target_verbatim_in_article": re.sub(r"\s+", " ", target).strip() in re.sub(r"\s+", " ", article),
        "numbers_preserved": target_numbers == neutral_numbers,
        "names_preserved": target_names <= neutral_names,
        "qualifications_preserved": markers(QUAL, target) <= markers(QUAL, neutral),
        "causal_relations_preserved": markers(CAUSE, target) <= markers(CAUSE, neutral),
        "main_argument_recall": round(content_recall(neutral, target), 3),
    }
    checks["meaning_preserved"] = (
        checks["target_verbatim_in_article"]
        and checks["numbers_preserved"]
        and checks["names_preserved"]
        and checks["qualifications_preserved"]
        and checks["causal_relations_preserved"]
        and checks["main_argument_recall"] >= 0.8
    )
    changed = 1 - content_recall(target, neutral)
    checks["style_gap_content_dropout"] = round(changed, 3)
    checks["useful_style_contrast"] = checks["style_gap_content_dropout"] >= 0.15
    return checks


def extractive_neutral(target: str) -> str:
    cleaned = []
    for sentence in sentences(target):
        cleaned.append(STARTER.sub("", sentence).strip())
    return " ".join(part for part in cleaned if part)


def stricter_guest(body: str) -> bool:
    lead = body[:800]
    speakers = set(SPEAKER.findall(lead))
    return bool(GUEST.search(lead) or len(speakers) >= 2)


def rewrite(passage: str) -> str:
    prompt = (
        "Rewrite the passage as plain explanatory prose. Keep every number, name, role, "
        "negation, and causal relation. Do not add people, examples, or advice. "
        "Output only the rewrite.\n\nPASSAGE:\n" + passage
    )
    payload = json.dumps({
        "model": "llama3.2:latest",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "seed": 250, "num_predict": 400},
    }).encode()
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode())
    return (body.get("response") or "").strip()


def main() -> None:
    dear = {row["id"]: row for row in read_jsonl(DEAR)}
    included = {row["id"]: row for row in read_jsonl(INCLUDED)}
    articles = {}
    for row in read_jsonl(MANIFEST):
        if row.get("task") == "complete_article" and row.get("split") == "train":
            articles.setdefault(row["source_document_id"], row["output"])
    eligible = []
    blocked_guest = 0
    for row in read_jsonl(DEAR):
        if not row["historical_filter_pass"]:
            continue
        body = articles.get(row["id"])
        if not body:
            continue
        if stricter_guest(body):
            blocked_guest += 1
            continue
        pieces = sentences(body)
        if pieces and pieces[0].lower().startswith("dear saastr"):
            pieces = pieces[1:]
        window = " ".join(pieces[:3])
        if len(words(window)) < 40:
            continue
        eligible.append((row, window, body))
    eligible.sort(key=lambda item: item[0]["id"])
    step = max(1, len(eligible) // 12)
    chosen = eligible[::step][:12]
    records = []
    for index, (row, window, body) in enumerate(chosen):
        neutral = extractive_neutral(window)
        checks = audit_pair(neutral, window, body)
        record = {
            "id": row["id"],
            "title": included[row["id"]]["title"],
            "split": "train",
            "target_verbatim": True,
            "construction": "extractive_discourse_marker_removal",
            "neutral": neutral,
            "target": window,
            "checks": checks,
            "model_rewrite": None,
            "training_cleared": False,
            "human_approved": False,
        }
        if index < 4:
            try:
                drafted = rewrite(window)
            except Exception as exc:  # noqa: BLE001
                record["model_rewrite"] = {"error": str(exc)}
            else:
                record["model_rewrite"] = {
                    "model": "llama3.2:latest",
                    "temperature": 0,
                    "text": drafted,
                    "checks": audit_pair(drafted, window, body) | {"target_is_model_text": True},
                }
                record["model_rewrite"]["checks"]["target_verbatim_in_article"] = window in re.sub(r"\s+", " ", body)
                # The rewrite target remains the authentic window. Meaning is neutral vs that window.
                record["model_rewrite"]["checks"] = audit_pair(drafted, window, body)
                record["model_rewrite"]["checks"]["authentic_target"] = True
        records.append(record)
    extractive_ok = sum(row["checks"]["meaning_preserved"] for row in records)
    contrast = sum(row["checks"]["useful_style_contrast"] for row in records)
    rewrites = [row["model_rewrite"] for row in records if row["model_rewrite"] and "checks" in row["model_rewrite"]]
    rewrite_ok = sum(item["checks"]["meaning_preserved"] for item in rewrites)
    report = {
        "population": "question-titled Dear SaaStr rows in the train-owned included set that pass the historical authorship filter",
        "eligible_after_stricter_guest_scan": len(eligible),
        "stricter_guest_blocks_among_historical_passes_with_body": blocked_guest,
        "sample": len(records),
        "extractive_meaning_preserved": extractive_ok,
        "extractive_with_style_contrast": contrast,
        "model": "llama3.2:latest",
        "model_rewrites": len(rewrites),
        "model_meaning_preserved": rewrite_ok,
        "training_cleared": False,
        "distinct_from_preference_pairs": "Targets are authentic author text. Earlier preference pilots rewrote the author into a negative. This pilot asks whether a neutral source can keep that author text's meaning.",
        "tinystyler": "TinyStyler trains an 800M model to reconstruct a text from a paraphrase conditioned on an authorship embedding. This pilot does not train that model. It only tests whether a faithful neutral source can be built from train-owned Lemkin text.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "style_feasibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (EXP / "raw" / "style_pairs.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
