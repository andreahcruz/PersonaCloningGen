"""CPU-only full-document length audit. Reads sources; writes this experiment only."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from host_finetune.build_sft_from_cleaned_sources import (  # noqa: E402
    DEFAULT_MIN_WORDS,
    FALLBACK_TOPIC,
    MIN_WORDS,
    _title,
)
from host_finetune.llama_chat_format import training_text_from_row  # noqa: E402
from host_finetune.sft_chunk_utils import instruction_for  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
TOKENIZER = Path("host_finetune/output/lemkin_lora_relabel")
PIN = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"
LIMITS = (512, 1024, 2048, 4096, 8192)
TEXT = {
    "blog": "content",
    "linkedin": "content",
    "x": "text",
    "youtube_jason": "transcript_text",
    "youtube_saastr": "transcript_text",
}
RAW_FILES = {
    "blog": "data/jasonlemkin_blog.jsonl",
    "linkedin": "data/jasonlemkinlinkedin.jsonl",
    "x": "data/jasonlk_originals.jsonl",
    "youtube_jason": "data/jasonmlemkinyoutubetranscripts.jsonl",
    "youtube_saastr": "data/saastryoutubetranscripts.jsonl",
}
CLEAN_FILES = {
    "blog": "data/cleaned/jasonlemkin_blog.jsonl",
    "linkedin": "data/cleaned/jasonlemkinlinkedin.jsonl",
    "x": "data/cleaned/jasonlk_originals.jsonl",
    "youtube_jason": "data/cleaned/jasonmlemkinyoutubetranscripts.jsonl",
    "youtube_saastr": "data/cleaned/saastryoutubetranscripts.jsonl",
}
INTERVIEW = re.compile(r"\b(interview|panel|fireside|podcast|roundtable|keynote)\b", re.I)
SPEAKER = re.compile(r"(?m)^([A-Z][A-Za-z .'-]{1,40}):\s")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[int], p: float) -> int | None:
    if not values:
        return None
    rank = math.ceil(p / 100 * len(values)) - 1
    return values[min(max(rank, 0), len(values) - 1)]


def summarize(values: list[int]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "total": int(sum(ordered)),
        "mean": round(statistics.fmean(ordered), 1) if ordered else None,
        "median": percentile(ordered, 50),
        "p75": percentile(ordered, 75),
        "p90": percentile(ordered, 90),
        "p95": percentile(ordered, 95),
        "p99": percentile(ordered, 99),
        "max": ordered[-1] if ordered else None,
    }


def n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def load_tokenizer():
    from transformers import AutoTokenizer

    digest = sha256(TOKENIZER / "tokenizer.json")
    if digest != PIN:
        raise SystemExit(f"tokenizer.json hash {digest} != pin {PIN}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    tokenizer.model_max_length = 10**9
    return tokenizer, digest


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                yield line_no, json.loads(line)


def body_of(source: str, row: dict) -> str:
    return str(row.get(TEXT[source]) or "").strip()


def chat_length(tokenizer, source: str, row: dict, body: str) -> tuple[int, int, str]:
    title_key = {"blog": "title", "youtube_jason": "video_title", "youtube_saastr": "video_title"}.get(source)
    title = _title(row, title_key, source, body)
    instruction = instruction_for(source, title)
    rendered = training_text_from_row(tokenizer, instruction, "", body)
    return n_tokens(tokenizer, body), n_tokens(tokenizer, rendered), title


def source_flags(source: str, row: dict, title: str, body: str) -> dict:
    flags = {}
    if source == "x":
        flags["reply"] = bool(row.get("is_reply"))
        flags["repost"] = bool(row.get("is_repost_or_quote"))
        flags["username"] = row.get("username")
    if source == "linkedin":
        flags["author"] = row.get("author")
    if source.startswith("youtube"):
        flags["channel"] = row.get("channel")
        flags["video_id"] = row.get("video_id")
        flags["interview_title"] = bool(INTERVIEW.search(title or ""))
        speakers = {match.group(1).strip() for match in SPEAKER.finditer(body[:8000])}
        flags["speaker_labels"] = len(speakers)
    if source == "blog":
        flags["url"] = row.get("url")
    return flags


def fit_table(rows: list[dict], length_key: str) -> dict:
    total_body = sum(row["body_tokens"] for row in rows)
    table = {}
    for limit in LIMITS:
        kept = [row for row in rows if row[length_key] <= limit]
        dropped = len(rows) - len(kept)
        kept_body = sum(row["body_tokens"] for row in kept)
        table[str(limit)] = {
            "documents": len(kept),
            "documents_pct": round(100 * len(kept) / len(rows), 2) if rows else None,
            "excluded_documents": dropped,
            "body_tokens_retained": kept_body,
            "body_tokens_retained_pct": round(100 * kept_body / total_body, 2) if total_body else None,
            "supervised_plus_eot_estimate": kept_body + len(kept),
        }
    return table


def by_source_balance(rows: list[dict], length_key: str) -> dict:
    result = {}
    for limit in LIMITS:
        kept = [row for row in rows if row[length_key] <= limit]
        docs = Counter(row["source"] for row in kept)
        tokens = Counter()
        for row in kept:
            tokens[row["source"]] += row["body_tokens"]
        result[str(limit)] = {
            "documents": dict(docs),
            "body_tokens": dict(tokens),
        }
    return result


def hybrid(rows: list[dict], target_tokens: int = 512) -> dict:
    """Previous-context budget if a 512-token slice must also fit."""
    out = {}
    for limit in (1024, 2048, 4096):
        budgets = []
        coverages = []
        cannot = 0
        for row in rows:
            if row["chat_tokens"] <= limit:
                continue
            overhead = row["chat_tokens"] - row["body_tokens"]
            target = min(target_tokens, row["body_tokens"])
            budget = limit - overhead - target
            available = max(0, row["body_tokens"] - target)
            if budget <= 0:
                cannot += 1
                used = 0
            else:
                used = min(budget, available)
            budgets.append(max(0, used))
            coverages.append((used + target) / row["body_tokens"] if row["body_tokens"] else 0)
        ordered = sorted(budgets)
        out[str(limit)] = {
            "over_limit_documents": len(budgets),
            "cannot_fit_512_token_target": cannot,
            "previous_context_tokens_median": percentile(ordered, 50) if ordered else None,
            "previous_context_tokens_p10": percentile(ordered, 10) if ordered else None,
            "median_fraction_of_body_in_window": round(statistics.median(coverages), 3) if coverages else None,
            "assumption": "overhead = full chat tokens minus body tokens; target slice = min(512, body)",
        }
    return out


def count_training(path: Path) -> dict:
    counts = Counter()
    roles = Counter()
    docs = set()
    rows = 0
    if not path.is_file():
        return {"missing": str(path)}
    for _, row in iter_jsonl(path):
        if row.get("record_type") == "meta":
            continue
        rows += 1
        source = row.get("source") or "unknown"
        counts[source] += 1
        roles[f"{source}:{row.get('sft_role') or 'unlabeled'}"] += 1
        if row.get("source_file") and row.get("source_line"):
            docs.add((row.get("source_file"), str(row.get("source_line"))))
    return {"rows": rows, "by_source": dict(counts), "by_source_role": dict(roles), "source_documents": len(docs)}


def reconstruct(chunk_path: Path, eligible: dict[tuple, str]) -> dict:
    groups = defaultdict(list)
    for _, row in iter_jsonl(chunk_path):
        key = (row.get("source_file"), str(row.get("source_line")))
        if key in eligible:
            groups[key].append(str(row.get("output") or ""))
    full = 0
    partial = 0
    missing = 0
    ratios = []
    for key, body in eligible.items():
        chunks = groups.get(key)
        if not chunks:
            missing += 1
            continue
        flat = " ".join(body.split())
        pos = 0
        found = 0
        for chunk in chunks:
            piece = " ".join(chunk.split())
            if not piece:
                continue
            at = flat.find(piece, pos)
            if at < 0:
                at = flat.find(piece)
            if at >= 0:
                found += len(piece)
                pos = at + len(piece)
        ratio = found / len(flat) if flat else 0
        ratios.append(ratio)
        if ratio >= 0.98:
            full += 1
        else:
            partial += 1
    return {
        "chunk_file": str(chunk_path),
        "eligible_documents": len(eligible),
        "fully_reconstructed_98pct": full,
        "partial": partial,
        "absent": missing,
        "median_coverage": round(statistics.median(ratios), 3) if ratios else None,
    }


def main() -> None:
    tokenizer, digest = load_tokenizer()
    records = []
    inventory = {"raw": {}, "cleaned": {}, "eligible": {}}
    speaker_examples = []
    bodies = {}
    for source, rel in CLEAN_FILES.items():
        path = ROOT / rel
        raw_path = ROOT / RAW_FILES[source]
        raw_n = raw_tokens = raw_empty = 0
        for _, row in iter_jsonl(raw_path):
            raw_n += 1
            text = body_of(source, row)
            if not text:
                raw_empty += 1
                continue
            raw_tokens += n_tokens(tokenizer, text)
        cleaned_n = cleaned_tokens = cleaned_short = 0
        floor = MIN_WORDS.get(source, DEFAULT_MIN_WORDS)
        interview_n = multi_speaker = 0
        authors = Counter()
        for line_no, row in iter_jsonl(path):
            cleaned_n += 1
            text = body_of(source, row)
            words = len(text.split())
            if words < floor:
                cleaned_short += 1
                continue
            body_tokens, chat_tokens, title = chat_length(tokenizer, source, row, text)
            flags = source_flags(source, row, title, text)
            cleaned_tokens += body_tokens
            if flags.get("interview_title"):
                interview_n += 1
            if flags.get("speaker_labels", 0) >= 2:
                multi_speaker += 1
                if len(speaker_examples) < 8:
                    speaker_examples.append({"source": source, "line": line_no, "title": title[:160], "labels": flags["speaker_labels"]})
            authors[str(flags.get("author") or flags.get("username") or flags.get("channel") or "")] += 1
            record = {
                "source": source,
                "line": line_no,
                "words": words,
                "body_tokens": body_tokens,
                "chat_tokens": chat_tokens,
                "title": title[:180],
                "video_id": flags.get("video_id"),
                "interview_title": flags.get("interview_title", False),
                "reply": flags.get("reply", False),
                "repost": flags.get("repost", False),
            }
            records.append(record)
            bodies[(CLEAN_FILES[source].split("/")[-1], str(line_no))] = text
        inventory["raw"][source] = {"documents": raw_n, "empty_body": raw_empty, "body_tokens": raw_tokens, "path": RAW_FILES[source]}
        inventory["cleaned"][source] = {
            "documents": cleaned_n,
            "below_word_floor": cleaned_short,
            "word_floor": floor,
            "path": rel,
        }
        inventory["eligible"][source] = {
            "documents": sum(1 for row in records if row["source"] == source),
            "authors_or_channels": dict(authors),
            "interview_title": interview_n,
            "multi_speaker_label": multi_speaker,
        }
        print(source, "eligible", inventory["eligible"][source]["documents"], flush=True)

    eligible_rows = records
    per_source = {}
    for source in CLEAN_FILES:
        subset = [row for row in eligible_rows if row["source"] == source]
        per_source[source] = {
            "body": summarize([row["body_tokens"] for row in subset]),
            "chat": summarize([row["chat_tokens"] for row in subset]),
            "fit_on_chat_length": fit_table(subset, "chat_tokens"),
            "fit_on_body_length": fit_table(subset, "body_tokens"),
        }
    social = [row for row in eligible_rows if row["source"] in {"blog", "linkedin", "x"}]
    youtube = [row for row in eligible_rows if row["source"].startswith("youtube")]
    written = {
        "all_eligible": {
            "body": summarize([row["body_tokens"] for row in eligible_rows]),
            "chat": summarize([row["chat_tokens"] for row in eligible_rows]),
            "fit_on_chat_length": fit_table(eligible_rows, "chat_tokens"),
        },
        "without_youtube": {
            "body": summarize([row["body_tokens"] for row in social]),
            "chat": summarize([row["chat_tokens"] for row in social]),
            "fit_on_chat_length": fit_table(social, "chat_tokens"),
            "balance": by_source_balance(social, "chat_tokens"),
        },
        "youtube_only": {
            "body": summarize([row["body_tokens"] for row in youtube]),
            "chat": summarize([row["chat_tokens"] for row in youtube]),
            "fit_on_chat_length": fit_table(youtube, "chat_tokens"),
        },
    }
    training = {
        "active_v2_control": count_training(ROOT / "experiments/EXP-20261108-007-instruction-pair-v2/raw/control.jsonl"),
        "historical_relabel": count_training(ROOT / "experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl"),
        "historical_balanced_512": count_training(ROOT / "host_finetune/data/dataset_fit512_keepbreaks_balanced.jsonl"),
        "chunked_cleaned_sources": count_training(ROOT / "host_finetune/data/dataset_from_cleaned_sources.jsonl"),
    }
    # Supervised target tokens in the active trainer file, blog slices only.
    supervised = Counter()
    supervised_rows = Counter()
    control = ROOT / "experiments/EXP-20261108-007-instruction-pair-v2/raw/control.jsonl"
    for _, row in iter_jsonl(control):
        if row.get("record_type") == "meta":
            continue
        supervised[row.get("source") or "unknown"] += n_tokens(tokenizer, str(row.get("output") or ""))
        supervised_rows[row.get("sft_role") or "unknown"] += n_tokens(tokenizer, str(row.get("output") or ""))
    training["active_v2_supervised_body_tokens"] = dict(supervised)
    training["active_v2_supervised_by_role"] = dict(supervised_rows)

    eligible_text = {(CLEAN_FILES[row["source"]].split("/")[-1], str(row["line"])): bodies[(CLEAN_FILES[row["source"]].split("/")[-1], str(row["line"]))] for row in eligible_rows}
    # Release the large map's unused raw strings after reconstruction of the two chunk files.
    reconstruction = {
        "from_1600_char_builder": reconstruct(ROOT / "host_finetune/data/dataset_from_cleaned_sources.jsonl", eligible_text),
        "from_active_v2_control": reconstruct(ROOT / "experiments/EXP-20261108-007-instruction-pair-v2/raw/control.jsonl", {k: v for k, v in eligible_text.items() if k[0] == "jasonlemkin_blog.jsonl"}),
    }
    overhead = [row["chat_tokens"] - row["body_tokens"] for row in eligible_rows]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": {"path": str(TOKENIZER), "tokenizer_json_sha256": digest, "revision_pin": "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"},
        "assumption": "Eligible means cleaned document at or above the builder word floor (50; X is 12). Fit uses the full Llama chat string of a complete-post instruction plus the full document. No truncation.",
        "inventory": inventory,
        "per_source": per_source,
        "comparisons": written,
        "hybrid_previous_context": {
            "social": hybrid(social),
            "all_eligible": hybrid(eligible_rows),
        },
        "chat_overhead_tokens": summarize(overhead),
        "training_files": training,
        "reconstruction": reconstruction,
        "speaker_examples": speaker_examples,
        "environment": {"python": sys.version, "platform": platform.platform()},
    }
    metrics = OUT / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "lengths.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "eligible": {k: v["documents"] for k, v in inventory["eligible"].items()},
        "social_fit": written["without_youtube"]["fit_on_chat_length"],
        "youtube_body": written["youtube_only"]["body"],
        "all_body": written["all_eligible"]["body"],
    }, indent=2))


if __name__ == "__main__":
    main()
