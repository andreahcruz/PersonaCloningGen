"""Freeze the eight-document sentences, then run two Qwen configurations.

The sentence file is written before the first model call. No third prompt is used.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "experiments/EXP-20261123-002-editors-style-imitation/metrics/audit_sample.json"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
WORD_CAP = 700
WINDOW_WORDS = 160
PER_WINDOW = 2
MAX_SENTENCES = 8
MODEL = "qwen2.5:14b"

SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
DIGIT_RE = re.compile(r"\d+")
NEGATION_RE = re.compile(r"n't|\b(?:not|never|no)\b", re.IGNORECASE)
CAUSE_RE = re.compile(r"\b(?:because|therefore|caused|led to)\b", re.IGNORECASE)

SYSTEM_A = (
    "You convert one source sentence into one style-neutral sentence, or you refuse. "
    "Copy every number and unit exactly. Keep the same person as the subject. "
    "If the source is a question, your line must be a question. "
    "If the source contains quotation marks, the quoted words must appear unchanged. "
    "Keep negation, hedging, and causal markers that are in the source. "
    "Do not use slang or an exclamation mark. "
    "If you cannot do all of this, output exactly REJECT. Output one line only."
)
SYSTEM_B = (
    "You return one JSON object and no other text. "
    "Keys are modality, evidence, and statement. "
    "modality is assertion, question, quotation, hedge, conditional, or reject. "
    "evidence is an exact substring of the source sentence. "
    "statement is one style-neutral sentence whose numbers all appear in evidence. "
    "Keep questions as questions, quoted words unchanged, and negation, hedges, and causes. "
    "If you cannot, use modality reject, an empty evidence string, and statement REJECT."
)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_passages(ids: list[str]) -> dict:
    wanted = set(ids)
    meta = {}
    for row in iter_jsonl(SEQUENCES):
        if row["id"] in wanted:
            meta[row["id"]] = row
    needed = {row["source_line"]: row["id"] for row in meta.values()}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[needed[index]] = json.loads(line)["content"]
    out = {}
    for doc_id in ids:
        out[doc_id] = {
            "id": doc_id,
            "title": meta[doc_id].get("title"),
            "split": meta[doc_id].get("split"),
            "passage": " ".join(bodies[doc_id].split()[:WORD_CAP]),
        }
    return out


def select(passage: str) -> list[dict]:
    spans = []
    for match in SENTENCE_RE.finditer(passage):
        text = match.group().strip()
        words = text.split()
        if 8 <= len(words) <= 55:
            score = 0
            if DIGIT_RE.search(text):
                score += 3
            if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text):
                score += 2
            if CAUSE_RE.search(text) or NEGATION_RE.search(text):
                score += 1
            spans.append({"text": text, "start": match.start(), "score": score})
    words = passage.split()
    selected = []
    seen = set()
    for window_start in range(0, max(len(words), 1), WINDOW_WORDS):
        window_end = min(window_start + WINDOW_WORDS, len(words))
        prefix = " ".join(words[:window_start])
        start_char = len(prefix) + (1 if prefix else 0)
        end_char = len(" ".join(words[:window_end]))
        ranked = [span for span in spans if start_char <= span["start"] < end_char and span["text"] not in seen]
        ranked.sort(key=lambda span: (-span["score"], span["start"]))
        for span in ranked[:PER_WINDOW]:
            selected.append(span)
            seen.add(span["text"])
    selected.sort(key=lambda span: (-span["score"], span["start"]))
    return selected[:MAX_SENTENCES]


def ollama(system: str, sentence: str) -> str:
    body = json.dumps({
        "model": MODEL,
        "system": system,
        "prompt": "SOURCE SENTENCE:\n" + sentence,
        "stream": False,
        "options": {"temperature": 0, "seed": 298, "num_predict": 160},
    }).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("response", "").strip()


def main() -> None:
    sample = json.loads(AUDIT.read_text(encoding="utf-8"))
    frozen_path = EXP / "metrics" / "frozen_sentences.json"
    if not frozen_path.exists():
        passages = load_passages(sample["ids"])
        frozen = []
        for doc_id in sample["ids"]:
            record = passages[doc_id]
            for index, span in enumerate(select(record["passage"])):
                frozen.append({
                    "id": doc_id,
                    "title": record["title"],
                    "split": record["split"],
                    "sentence_index": index,
                    "sentence": span["text"],
                })
        frozen_path.parent.mkdir(parents=True, exist_ok=True)
        frozen_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
        print("froze", len(frozen), flush=True)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    raw = EXP / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, system in (("config_a", SYSTEM_A), ("config_b", SYSTEM_B)):
        path = raw / f"{name}.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    done.add((row["id"], row["sentence_index"]))
        with path.open("a", encoding="utf-8") as handle:
            for row in frozen:
                key = (row["id"], row["sentence_index"])
                if key in done:
                    continue
                text = ollama(system, row["sentence"])
                record = {**row, "config": name, "output": text}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(name, row["id"], row["sentence_index"], text[:80].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
