"""Length-matched topic preferences from eligible training posts.

Confirmation drafts, development requests, and reserved evaluation text are not inputs.
Authentic posts are chosen only when they support the constructed angle.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CURRICULUM = ROOT / "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl"
JOBS = ROOT / "experiments/EXP-20261202-003-model-tournament/config/jobs.jsonl"
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
WORD = re.compile(r"[A-Za-z0-9']+")
URL = re.compile(r"https?://\S+|pic\.twitter\.com/\S+", re.I)
RATIO = 1.25
PROMO = (
    "saastr annual", "saastr ai", "join us", "register now", "great lineup", "sign up",
    "platinum", "sponsor", "tickets", "saastrdeploy", "see you in", "our first-ever",
    "speakers &", "speaker lineup",
)
BLOCK_PHRASES = (
    "first two quarters", "account executive", "fifty people", "first renewal",
    "logo churn", "too expensive", "found a market", "already bought", "keep selling",
    "large company instead", "separate from sales",
)
NEIGHBORS = {
    "sales leadership": {"startup hiring", "outbound sales", "founder-led sales"},
    "startup hiring": {"sales leadership", "startup fundraising"},
    "founder-led sales": {"sales leadership", "outbound sales"},
    "customer retention": {"customer churn", "customer success"},
    "customer churn": {"customer retention", "customer success"},
    "customer success": {"customer retention", "customer churn"},
    "startup fundraising": {"startup investors", "startup boards"},
    "startup investors": {"startup fundraising", "startup boards"},
    "startup boards": {"startup fundraising", "startup investors"},
    "saas pricing": {"multi-product strategy", "growth efficiency"},
    "multi-product strategy": {"saas pricing", "startup competition"},
    "startup competition": {"AI adoption", "outbound sales"},
    "AI adoption": {"startup competition", "saas pricing"},
    "outbound sales": {"sales leadership", "startup hiring"},
    "growth efficiency": {"startup fundraising", "saas pricing"},
}
ANGLES = [
    {"id": "quota", "topic": "sales leadership", "phrase": "whether a sales leader should still carry a personal quota", "need": [["personal quota", "carry a quota", "carrying quota"]]},
    {"id": "mishire", "topic": "startup hiring", "phrase": "what a mis-hire does to a small team", "need": [["mis-hire", "mishire", "mis hire"]]},
    {"id": "recruiter", "topic": "startup hiring", "phrase": "when a startup should pay for a recruiter", "need": [["recruiter"]]},
    {"id": "nrr_limits", "topic": "customer retention", "phrase": "what net revenue retention does and does not prove", "need": [["nrr", "net revenue retention", "net retention"]]},
    {"id": "churn_lag", "topic": "customer churn", "phrase": "why churn is a lagging signal", "need": [["churn"], ["lagging", "lag behind", "shows up late", "months later"]]},
    {"id": "round_size", "topic": "startup fundraising", "phrase": "how large the next round should be", "need": [["round"], ["million", "$"]]},
    {"id": "packaging", "topic": "saas pricing", "phrase": "how to package a higher-priced edition", "need": [["tier", "packaging", "edition"], ["price", "priced", "pricing"]]},
    {"id": "first_sdr", "topic": "outbound sales", "phrase": "whether the first SDR should come before a closer", "need": [["sdr"]]},
    {"id": "cs_after", "topic": "customer success", "phrase": "what customer success owns once the contract is signed", "need": [["customer success"], ["onboarding", "csm", "post-sale", "after the sale", "renewal"]]},
    {"id": "competitor_entry", "topic": "startup competition", "phrase": "how to respond when a larger competitor shows up", "need": [["competitor"]]},
    {"id": "board_between", "topic": "startup boards", "phrase": "what a CEO should tell the board between meetings", "need": [["board"], ["board update", "board deck", "monthly update", "send the board"]]},
    {"id": "founder_on_call", "topic": "founder-led sales", "phrase": "why early buyers want the founder on the first calls", "need": [["founder"], ["demo", "on the call", "first call", "founder-led"]]},
    {"id": "hard_investor", "topic": "startup investors", "phrase": "what a difficult investor changes in a company", "need": [["investor"], ["difficult investor", "bad investor", "hostile", "cap table"]]},
    {"id": "second_product", "topic": "multi-product strategy", "phrase": "when a second product is a distraction", "need": [["second product", "multi-product", "multiple products"]]},
    {"id": "ai_budget", "topic": "AI adoption", "phrase": "what AI changes in a software budget", "need": [["budget", "spend", "cost"], ["chatgpt", "gpt", " llm", " ai "]]},
]


def words(text: str) -> list[str]:
    return WORD.findall(text or "")


def folded(text: str) -> str:
    return f" {URL.sub(' ', text or '').casefold()} "


def frozen_groups() -> set[str]:
    found = set()
    with FROZEN.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
                found.add(str(row["group_id"]))
    return found


def blocked_subjects() -> list[str]:
    found = []
    with JOBS.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("stage") in {"screen", "confirmation", "extra_seed", "tasks"} and row.get("medium") in {"x", "linkedin", "blog"}:
                found.append(row.get("subject") or "")
    return found


def too_close(phrase: str, subjects: list[str]) -> bool:
    if any(item in phrase.casefold() for item in BLOCK_PHRASES):
        return True
    left = {word.casefold() for word in words(phrase) if len(word) > 3}
    for subject in subjects:
        right = {word.casefold() for word in words(subject) if len(word) > 3}
        if not left or not right:
            continue
        overlap = left & right
        if len(overlap) >= 4 and len(overlap) / len(left) >= 0.5:
            return True
    return False


def supports(text: str, angle: dict) -> bool:
    blob = folded(text)
    return all(any(term in blob for term in group) for group in angle["need"])


def is_promo(text: str) -> bool:
    blob = folded(text)
    return any(marker in blob for marker in PROMO)


def is_title(text: str) -> bool:
    body = URL.sub(" ", text or "").strip()
    count = len(words(body))
    if count < 8:
        return True
    if count <= 14 and body.count(".") + body.count("?") + body.count("!") <= 1:
        return True
    return False


def platform_ok(medium: str, text: str) -> bool:
    if medium == "x":
        return 8 <= len(words(text)) and len(text) <= 280
    if medium == "linkedin":
        return len(words(text)) >= 40 and len(text) <= 3000
    return False


def length_ok(medium: str, left: str, right: str) -> bool:
    a, b = len(left), len(right)
    if min(a, b) < 40:
        return False
    limit = 1.25 if medium == "x" else 1.40
    return max(a, b) / min(a, b) <= limit


def link_heavy(text: str) -> bool:
    raw = text or ""
    urls = URL.findall(raw)
    if sum(len(item) for item in urls) > 0.25 * max(1, len(raw)):
        return True
    start = raw.strip().casefold()
    return start.startswith("my answer to") or start.startswith("sign up")


def prompt_for(medium: str, phrase: str) -> str:
    name = "X" if medium == "x" else "LinkedIn"
    article = "an" if medium == "x" else "a"
    return f"Write {article} {name} post in the style of Jason Lemkin about: {phrase}"


def load_rows(blocked_groups: set[str]) -> list[dict]:
    rows = []
    with CURRICULUM.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("kind") != "topic" or row.get("medium") not in {"x", "linkedin"}:
                continue
            if str(row.get("group_id") or "") in blocked_groups:
                continue
            text = (row.get("output") or "").strip()
            if not text:
                continue
            rows.append({
                "medium": row["medium"],
                "topic": row.get("topic") or "",
                "source_document_id": row.get("source_document_id"),
                "group_id": row.get("group_id"),
                "text": text,
                "chars": len(text),
                "promo": is_promo(text),
                "title": is_title(text),
                "platform": platform_ok(row["medium"], text),
            })
    return rows


def too_similar(left: str, right: str) -> bool:
    a = " ".join(left.casefold().split())
    b = " ".join(right.casefold().split())
    if a == b or a[:80] == b[:80]:
        return True
    return SequenceMatcher(None, a[:500], b[:500]).ratio() > 0.82


def match_length(chosen: dict, pool: list[dict], used_rejected: Counter, predicate) -> dict | None:
    candidates = [row for row in pool if predicate(row) and used_rejected[row["source_document_id"]] < 2]
    candidates.sort(key=lambda row: abs(row["chars"] - chosen["chars"]))
    for row in candidates:
        if too_similar(chosen["text"], row["text"]):
            continue
        if length_ok(chosen["medium"], chosen["text"], row["text"]):
            return row
    return None


def make_pair(chosen: dict, rejected: dict, category: str, phrase: str, angle_id: str) -> dict:
    return {
        "id": f"{category}-{chosen['medium']}-{angle_id}-{chosen['source_document_id']}-{rejected['source_document_id']}",
        "category": category,
        "medium": chosen["medium"],
        "topic": chosen["topic"],
        "angle_id": angle_id,
        "prompt": prompt_for(chosen["medium"], phrase),
        "chosen": chosen["text"],
        "rejected": rejected["text"],
        "chosen_source": chosen["source_document_id"],
        "rejected_source": rejected["source_document_id"],
        "chosen_group": chosen["group_id"],
        "rejected_group": rejected["group_id"],
        "chosen_origin": "authentic_training_post",
        "rejected_origin": "authentic_training_post",
        "chosen_chars": chosen["chars"],
        "rejected_chars": rejected["chars"],
        "chosen_platform": True,
        "rejected_platform": True,
        "context": "",
    }


def content_words(phrase: str) -> set[str]:
    stop = {"about", "after", "before", "which", "their", "there", "still", "rather", "should", "would", "could"}
    return {word for word in re.findall(r"[a-z0-9']+", phrase.casefold()) if len(word) > 4 and word not in stop}


def answers_phrase(text: str, phrase: str) -> bool:
    words = content_words(phrase)
    if len(words) < 3:
        return False
    folded = text.casefold()
    return sum(word in folded for word in words) >= 3


def main() -> None:
    subjects = blocked_subjects()
    claims = json.loads((EXP / "config/verified_claims.json").read_text(encoding="utf-8"))
    dropped_angles = []
    rows = load_rows(frozen_groups())
    by_key = defaultdict(list)
    for row in rows:
        by_key[(row["medium"], row["topic"])].append(row)
    pairs = []
    used_chosen = set()
    used_rejected = Counter()
    exclusions = Counter()
    by_source = {row["source_document_id"]: row for row in rows}
    chosen_claims = []
    seen_groups = set()
    for claim in claims:
        phrase = claim["phrase"]
        if too_close(phrase, subjects):
            dropped_angles.append(claim["source"])
            exclusions["near_development_request"] += 1
            continue
        chosen = by_source.get(claim["source"])
        if chosen is None:
            exclusions["source_missing_or_frozen"] += 1
            continue
        if not chosen["platform"] or chosen["promo"] or chosen["title"] or link_heavy(chosen["text"]):
            exclusions["chosen_not_eligible"] += 1
            continue
        if chosen["group_id"] in seen_groups:
            exclusions["duplicate_family"] += 1
            continue
        seen_groups.add(chosen["group_id"])
        chosen_claims.append((chosen, phrase))
    random.Random(2988001).shuffle(chosen_claims)
    claim_sources = {item["source"] for item in claims}
    topic_counts = Counter()
    category_counts = Counter()
    for chosen, phrase in chosen_claims:
        if topic_counts[chosen["topic"]] >= 16:
            exclusions["topic_cap"] += 1
            continue
        medium = chosen["medium"]
        pool = by_key[(medium, chosen["topic"])]
        neighbor_pool = []
        for topic in NEIGHBORS.get(chosen["topic"], ()):
            neighbor_pool.extend(by_key[(medium, topic)])
        promo_pool = [row for row in rows if row["medium"] == medium and row["promo"] and row["platform"]]
        title_pool = [
            row for row in rows
            if row["medium"] == medium and row["title"] and row["platform"] and row["source_document_id"] != chosen["source_document_id"]
        ]
        finders = {
            "D": (pool, lambda row, chosen=chosen, phrase=phrase, blocked=claim_sources: (
                row["source_document_id"] != chosen["source_document_id"]
                and row["source_document_id"] not in blocked
                and row["platform"] and not row["promo"] and not row["title"] and not link_heavy(row["text"])
                and not answers_phrase(row["text"], phrase)
            )),
            "A": (neighbor_pool, lambda row, phrase=phrase, blocked=claim_sources: (
                row["source_document_id"] not in blocked
                and row["platform"] and not row["promo"] and not row["title"] and not link_heavy(row["text"])
                and not answers_phrase(row["text"], phrase)
            )),
            "C": (promo_pool, lambda row, chosen=chosen: row["source_document_id"] != chosen["source_document_id"]),
        }
        if category_counts["B"] < 16:
            finders["B"] = (title_pool, lambda row, phrase=phrase: not answers_phrase(row["text"], phrase))
        rejected = None
        category = None
        for category in sorted(finders, key=lambda name: (category_counts[name], name)):
            source_pool, predicate = finders[category]
            rejected = match_length(chosen, source_pool, used_rejected, predicate)
            if rejected is not None:
                break
            exclusions[f"{category}_no_length_match"] += 1
        if rejected is None:
            continue
        angle_id = re.sub(r"[^a-z0-9]+", "-", phrase.casefold()).strip("-")[:48]
        pairs.append(make_pair(chosen, rejected, category, phrase, angle_id))
        used_chosen.add(chosen["source_document_id"])
        used_rejected[rejected["source_document_id"]] += 1
        category_counts[category] += 1
        topic_counts[chosen["topic"]] += 1
    repetition = 0
    for chosen, phrase in chosen_claims:
        if repetition >= 12:
            break
        if chosen["source_document_id"] in used_chosen or chosen["medium"] != "x":
            continue
        if chosen["chars"] > 240:
            continue
        tokens = chosen["text"].split()
        if len(tokens) < 16:
            continue
        half = tokens[: len(tokens) // 2]
        rejected_text = " ".join((half + half)[: len(tokens)])
        if rejected_text.strip() == chosen["text"].strip() or not length_ok(chosen["medium"], chosen["text"], rejected_text):
            exclusions["F_length"] += 1
            continue
        if not platform_ok(chosen["medium"], rejected_text):
            exclusions["F_platform"] += 1
            continue
        fake = {
            "text": rejected_text, "chars": len(rejected_text),
            "source_document_id": chosen["source_document_id"] + ":repeat",
            "group_id": chosen["group_id"], "platform": True,
        }
        angle_id = re.sub(r"[^a-z0-9]+", "-", phrase.casefold()).strip("-")[:48]
        pair = make_pair(chosen, fake, "F", phrase, angle_id)
        pair["rejected_origin"] = "controlled_repetition_of_the_chosen_post"
        pairs.append(pair)
        used_chosen.add(chosen["source_document_id"])
        repetition += 1
    # Interleave medium and category.
    buckets = defaultdict(list)
    for pair in pairs:
        buckets[(pair["medium"], pair["category"])].append(pair)
    for bucket in buckets.values():
        random.Random(2988003).shuffle(bucket)
    order = []
    keys = sorted(buckets)
    while any(buckets[key] for key in keys):
        for key in keys:
            if buckets[key]:
                order.append(buckets[key].pop())
    destination = EXP / "SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl"
    destination.write_text("".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in order), encoding="utf-8")
    schedule = EXP / "INTERLEAVED_PREFERENCE_SCHEDULE.csv"
    lines = ["step,id,medium,category,topic,angle_id,chosen_source,rejected_source"]
    for index, pair in enumerate(order, start=1):
        fields = [str(index), pair["id"], pair["medium"], pair["category"], pair["topic"], pair["angle_id"], str(pair["chosen_source"]), str(pair["rejected_source"])]
        lines.append(",".join(field.replace(",", " ") for field in fields))
    schedule.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "constructed_pairs": len(order),
        "dropped_angles": dropped_angles,
        "by_medium": dict(Counter(pair["medium"] for pair in order)),
        "by_category": dict(Counter(pair["category"] for pair in order)),
        "by_topic": dict(Counter(pair["topic"] for pair in order)),
        "exclusions": dict(exclusions),
        "pool_rows": len(rows),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/pair_build.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sample = ["# Pair sample", ""]
    seen = Counter()
    for pair in order:
        if seen[pair["category"]] >= 2:
            continue
        seen[pair["category"]] += 1
        sample.append(f"## {pair['category']} {pair['medium']} {pair['angle_id']}")
        sample.append("Prompt: " + pair["prompt"])
        sample.append("Chosen: " + pair["chosen"][:500])
        sample.append("Rejected: " + pair["rejected"][:500])
        sample.append("")
    (EXP / "metrics/pair_sample.md").write_text("\n".join(sample), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
