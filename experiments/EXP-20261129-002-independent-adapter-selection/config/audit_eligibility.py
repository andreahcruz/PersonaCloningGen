"""Provenance audit of quarantined public pages. Does not generate or train."""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEDGER = Path(r"D:\hf-models\quarantine\lemkin-independent\fetch_ledger.jsonl")
OUT = Path(__file__).resolve().parents[1] / "metrics" / "eligibility_audit.json"
WORD_RE = re.compile(r"[a-z0-9']+")


def norm_title(text: str) -> str:
    return " ".join(WORD_RE.findall((text or "").casefold()))


def words_of(text: str) -> list[str]:
    return WORD_RE.findall((text or "").casefold())


def minhash(text: str) -> tuple[int, ...]:
    tokens = words_of(text)
    grams = [" ".join(tokens[index:index + 8]) for index in range(max(0, len(tokens) - 7))]
    if not grams:
        return tuple(0 for _ in range(32))
    seeds = tuple(int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "little") for gram in grams)
    masks = tuple((seed + 1) * 0x9E3779B185EBCA87 & ((1 << 64) - 1) for seed in range(32))
    return tuple(min(value ^ mask for value in seeds) for mask in masks)


def jaccard(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    return sum(a == b for a, b in zip(left, right)) / len(left)


def add_jsonl(path: Path, urls: set[str], titles: set[str], bodies: list[str] | None, keys: tuple[str, ...]) -> None:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("url", "canonical", "source_url"):
                if row.get(key):
                    urls.add(str(row[key]).split("?")[0].rstrip("/"))
            for key in keys:
                if row.get(key):
                    titles.add(norm_title(str(row[key])))
            if bodies is not None and row.get("content"):
                bodies.append(row["content"])


def main() -> None:
    urls: set[str] = set()
    titles: set[str] = set()
    bodies: list[str] = []
    add_jsonl(ROOT / "data/cleaned/jasonlemkin_blog.jsonl", urls, titles, bodies, ("title",))
    add_jsonl(ROOT / "data/jasonlemkin_blog.jsonl", urls, titles, None, ("title",))
    add_jsonl(ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl", urls, titles, None, ("title", "instruction"))
    add_jsonl(ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl", urls, titles, None, ("title", "instruction"))
    add_jsonl(ROOT / "data/openai_ft/lemkin_gold_eval.jsonl", urls, titles, None, ("title", "instruction", "prompt"))
    for relative in (
        "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/pairs.jsonl",
        "experiments/EXP-20261127-007-dpo-full-blog/raw/pairs.jsonl",
        "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    ):
        add_jsonl(ROOT / relative, urls, titles, None, ("title", "prompt"))
    signatures = [minhash(text) for text in bodies]
    rows = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]
    decisions = []
    kept = []
    for row in rows:
        reasons = []
        if row.get("error") or row.get("status") != 200:
            reasons.append("fetch_failed")
        if not row.get("lemkin_byline"):
            reasons.append("not_lemkin_byline")
        title = row.get("title") or ""
        if len(norm_title(title)) < 3:
            reasons.append("missing_title")
        text = row.get("text") or ""
        if not (250 <= int(row.get("words") or 0) <= 12000):
            reasons.append("word_count")
        for candidate_url in (row.get("url"), row.get("final_url"), row.get("canonical")):
            if candidate_url and str(candidate_url).split("?")[0].rstrip("/") in urls:
                reasons.append("known_url")
                break
        if norm_title(title) in titles:
            reasons.append("known_title")
        signature = minhash(text) if not reasons else None
        if signature is not None:
            nearest = max(jaccard(signature, prior) for prior in signatures)
            if nearest >= 0.2:
                reasons.append("near_duplicate_body")
            row_signature = signature
        else:
            nearest = None
            row_signature = None
        decisions.append({
            "url": row.get("url"), "title": title, "words": row.get("words"),
            "lemkin_byline": row.get("lemkin_byline"), "reasons": reasons, "nearest_jaccard": nearest,
        })
        if not reasons and row_signature is not None:
            kept.append((row.get("url"), title, int(row.get("words") or 0), row_signature))
    unique = []
    for url, title, count, signature in sorted(kept, key=lambda item: item[0]):
        if any(jaccard(signature, prior[3]) >= 0.2 or norm_title(title) == norm_title(prior[1]) for prior in unique):
            continue
        unique.append((url, title, count, signature))
    ordered = sorted(item[0] for item in unique)
    shuffled = list(ordered)
    random.Random(29848).shuffle(shuffled)
    if len(shuffled) >= 80:
        panel, reserved = shuffled[:64], shuffled[64:]
    elif len(shuffled) >= 64:
        panel, reserved = shuffled[:48], shuffled[48:]
    else:
        panel, reserved = [], shuffled
    report = {
        "fetched": len(rows),
        "lemkin_byline": sum(bool(row.get("lemkin_byline")) for row in rows),
        "known_url_titles": len(urls),
        "cleaned_bodies_hashed": len(signatures),
        "eligible_before_internal_dedup": len(kept),
        "eligible_families": len(unique),
        "panel_size": len(panel),
        "reserved_size": len(reserved),
        "blocked": len(panel) == 0,
        "reason_counts": dict(defaultdict(int, {reason: sum(reason in item["reasons"] for item in decisions) for item in decisions for reason in item["reasons"]})),
        "panel_urls": panel,
        "reserved_urls": reserved,
    }
    reason_counts: dict[str, int] = defaultdict(int)
    for item in decisions:
        for reason in item["reasons"]:
            reason_counts[reason] += 1
    report["reason_counts"] = dict(reason_counts)
    titles_by_url = {url: title for url, title, _, _ in unique}
    report["panel"] = [{"url": url, "title": titles_by_url[url], "panel_index": index, "seed_a": 298000 + index, "seed_b": 298000 + index + 100003} for index, url in enumerate(panel)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("eligible", len(unique), "panel", len(panel), "reserved", len(reserved), "blocked", report["blocked"])
    print("reasons", dict(reason_counts))


if __name__ == "__main__":
    main()
