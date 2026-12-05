"""Draw the frozen independent sample. Writes prompts and identifiers, not article bodies."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261202-001-writing-convergence/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261129-002-independent-adapter-selection/config"))

from audit_eligibility import (  # noqa: E402
    LEDGER,
    jaccard,
    minhash,
    norm_title,
)
from build_coverage import topic_label  # noqa: E402

ASSIGNMENTS = ROOT / "experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl"
DATASET = ROOT / "experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl"
PANEL = ROOT / "research_campaign/INDEPENDENT_EVALUATION_MANIFEST.json"
WORD = re.compile(r"[a-z0-9']+")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def blog_reserve() -> list[dict]:
    from audit_eligibility import add_jsonl

    urls: set[str] = set()
    titles: set[str] = set()
    bodies: list[str] = []
    add_jsonl(ROOT / "data/cleaned/jasonlemkin_blog.jsonl", urls, titles, bodies, ("title",))
    add_jsonl(ROOT / "data/jasonlemkin_blog.jsonl", urls, titles, None, ("title",))
    add_jsonl(ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl", urls, titles, None, ("title", "instruction"))
    add_jsonl(ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl", urls, titles, None, ("title", "instruction"))
    add_jsonl(ROOT / "data/openai_ft/lemkin_gold_eval.jsonl", urls, titles, None, ("title", "instruction", "prompt"))
    signatures = [minhash(text) for text in bodies]
    kept = []
    for row in load_jsonl(LEDGER):
        reasons = []
        if row.get("error") or row.get("status") != 200 or not row.get("lemkin_byline"):
            continue
        title = row.get("title") or ""
        if len(norm_title(title)) < 3:
            continue
        if not (250 <= int(row.get("words") or 0) <= 12000):
            continue
        known = False
        for candidate in (row.get("url"), row.get("final_url"), row.get("canonical")):
            if candidate and str(candidate).split("?")[0].rstrip("/") in urls:
                known = True
        if known or norm_title(title) in titles:
            continue
        signature = minhash(row.get("text") or "")
        nearest = max(jaccard(signature, prior) for prior in signatures)
        if nearest >= 0.2:
            continue
        kept.append((row.get("url"), title, signature, sha(row.get("text") or "")))
    unique = []
    for url, title, signature, digest in sorted(kept, key=lambda item: item[0]):
        if any(jaccard(signature, prior[2]) >= 0.2 or norm_title(title) == norm_title(prior[1]) for prior in unique):
            continue
        unique.append((url, title, signature, digest))
    shuffled = [item[0] for item in unique]
    random.Random(29848).shuffle(shuffled)
    manifest = json.loads(PANEL.read_text(encoding="utf-8"))
    panel = {str(row.get("url") or "").rstrip("/") for row in manifest.get("panel") or []}
    by_url = {url: (title, digest) for url, title, _signature, digest in unique}
    reserved = [url for url in shuffled[64:] if url.rstrip("/") not in panel]
    order = list(reserved)
    random.Random(2987600).shuffle(order)
    drawn = []
    for url in order:
        if url not in by_url:
            continue
        title, digest = by_url[url]
        drawn.append({
            "medium": "blog",
            "source_id": url,
            "family_id": url.rstrip("/"),
            "title": title,
            "body_sha256": digest,
            "topic": None,
            "prompt": f"Write a blog post in the style of Jason Lemkin about: {title}",
        })
        if len(drawn) == 30:
            break
    return drawn


def collect_blocked() -> set[str]:
    blocked: set[str] = set()
    for row in load_jsonl(ASSIGNMENTS):
        if row.get("record_type") == "meta":
            continue
        if row.get("split") == "train" and row.get("group_id"):
            blocked.add(str(row["group_id"]))
    paths = [
        ROOT / "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl",
        ROOT / "experiments/EXP-20261202-005-social-topic-dpo/SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl",
        ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl",
        ROOT / "data/openai_ft/lemkin_gold_eval.jsonl",
    ]
    for path in paths:
        if not path.is_file():
            continue
        for row in load_jsonl(path):
            for key in ("source_id", "group_id", "document_id", "id", "chosen_id", "rejected_id"):
                if row.get(key):
                    blocked.add(str(row[key]))
    return blocked


def social_reserve(blocked: set[str]) -> tuple[list[dict], list[dict]]:
    wanted = {}
    for row in load_jsonl(ASSIGNMENTS):
        if row.get("record_type") == "meta" or row.get("split") != "test":
            continue
        platform = str(row.get("source_platform") or "").casefold()
        medium = "x" if platform in {"x", "twitter"} else "linkedin" if platform == "linkedin" else None
        if medium is None:
            continue
        family = str(row.get("group_id") or "")
        if not family or family in blocked:
            continue
        key = (str(row.get("source_file") or ""), int(row.get("source_line") or -1))
        wanted[key] = {"medium": medium, "family_id": family}
    texts = {}
    for row in load_jsonl(DATASET):
        key = (str(row.get("source_file") or ""), int(row.get("source_line") or -1))
        if key in wanted and key not in texts:
            texts[key] = row.get("output") or ""
    eligible = {"x": [], "linkedin": []}
    skipped_unlabeled = {"x": 0, "linkedin": 0}
    for key, meta in wanted.items():
        text = texts.get(key) or ""
        label = topic_label(text) if text else None
        if not label:
            skipped_unlabeled[meta["medium"]] += 1
            continue
        source = f"{key[0]}:{key[1]}"
        eligible[meta["medium"]].append({
            "medium": meta["medium"],
            "source_id": source,
            "family_id": meta["family_id"],
            "title": None,
            "body_sha256": sha(text),
            "topic": label,
            "prompt": (
                f"Write an X post in the style of Jason Lemkin about: {label}"
                if meta["medium"] == "x"
                else f"Write a LinkedIn post in the style of Jason Lemkin about: {label}"
            ),
        })
    draws = []
    notes = []
    for medium, seed in (("x", 2987700), ("linkedin", 2987800)):
        rows = eligible[medium]
        random.Random(seed).shuffle(rows)
        taken = rows[:30]
        notes.append({"medium": medium, "eligible": len(rows), "taken": len(taken), "unlabeled_skipped": skipped_unlabeled[medium]})
        draws.extend(taken)
    return draws, notes


def main() -> None:
    blogs = blog_reserve()
    blocked = collect_blocked()
    social, notes = social_reserve(blocked)
    rows = []
    counters = {"blog": 2987601, "x": 2987701, "linkedin": 2987801}
    for item in blogs + social:
        seed = counters[item["medium"]]
        counters[item["medium"]] += 1
        item["seed"] = seed
        item["key"] = f"{item['medium']}-{seed}"
        item["architecture_subset"] = seed <= {"blog": 2987610, "x": 2987710, "linkedin": 2987810}[item["medium"]]
        rows.append(item)
    manifest = {
        "registered_before_generation": True,
        "protocol": "EXPANDED_INDEPENDENT_EVALUATION_PLAN.md",
        "consumed_64_excluded": True,
        "counts": {medium: sum(1 for row in rows if row["medium"] == medium) for medium in ("blog", "x", "linkedin")},
        "social_pool": notes,
        "requests": rows,
    }
    (EXP / "INDEPENDENT_SAMPLE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"counts": manifest["counts"], "social_pool": notes}, indent=2))


if __name__ == "__main__":
    main()
