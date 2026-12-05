"""Read-only corpus and generation repetition audit. Does not edit source data."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "metrics"
CONTROL = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
PLAN = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/proposed_exposure_plan.jsonl"
ADMITTED = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
GENERATIONS = {
    "base_relabel_multitask": REPO / "experiments/EXP-20261112-001-multitask-persona-comparison/metrics/scored.json",
    "sqrt": REPO / "experiments/EXP-20261113-001-sqrt-length-loss/metrics/scored.json",
    "topicfree": REPO / "experiments/EXP-20261113-002-topic-free-social/metrics/scored.json",
    "topicfree_diagnostic": REPO / "experiments/EXP-20261113-002-topic-free-social/metrics/diagnostic.json",
}

PHRASES = {
    "so_i_had": re.compile(r"\bso i had\b", re.I),
    "echosign": re.compile(r"\bechosign\b", re.I),
    "adobe_sign": re.compile(r"\badobe sign\b", re.I),
    "adobe": re.compile(r"\badobe\b", re.I),
    "so_i": re.compile(r"^\s*so i\b", re.I),
}
END_MARKERS = (
    ("related", re.compile(r"\brelated\b", re.I)),
    ("http", re.compile(r"https?://", re.I)),
    ("leave_a_comment", re.compile(r"leave a comment", re.I)),
    ("subscribe", re.compile(r"\bsubscribe\b", re.I)),
    ("copyright", re.compile(r"©|all rights reserved", re.I)),
    ("transcript", re.compile(r"\btranscript\b", re.I)),
    ("interview", re.compile(r"\binterview(?:er|ee)?\b", re.I)),
)


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def shingles(text, size=8):
    words = norm(text).split()
    if len(words) < size:
        return set()
    step = 12
    return {" ".join(words[i:i + size]) for i in range(0, len(words) - size + 1, step)}


def phrase_hit(text):
    return {name: bool(pattern.search(text or "")) for name, pattern in PHRASES.items()}


def ending_flags(text):
    tail = (text or "")[-400:]
    return {name: bool(pattern.search(tail)) for name, pattern in END_MARKERS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = read_jsonl(CONTROL)[:4000]
    plan = read_jsonl(PLAN)
    admitted = read_jsonl(ADMITTED)
    by_id = {row["id"]: row for row in admitted}

    train_phrase = Counter()
    train_phrase_docs = defaultdict(set)
    train_phrase_tokens = Counter()
    by_task = Counter()
    for row in train:
        text = row.get("output") or ""
        task = row["task"] if row["task"] != "complete_short" else row["source"]
        by_task[task] += 1
        hits = phrase_hit(text)
        tokens = int(row.get("supervised_tokens") or 0)
        for name, hit in hits.items():
            if hit:
                train_phrase[f"{task}:{name}"] += 1
                train_phrase_docs[name].add(row.get("source_document_id") or row["id"])
                train_phrase_tokens[name] += tokens

    blogs = [row for row in admitted if row.get("source") == "blog" and row.get("split") == "train"]
    exact = defaultdict(list)
    prefix = defaultdict(list)
    for row in blogs:
        body = row.get("body") or ""
        exact[hashlib.sha256(norm(body).encode()).hexdigest()].append(row["id"])
        prefix[hashlib.sha256(norm(body)[:500].encode()).hexdigest()].append(row["id"])
    exact_groups = [ids for ids in exact.values() if len(ids) > 1]
    prefix_groups = [ids for ids in prefix.values() if len(ids) > 1 and len(set(ids)) > 1]

    index = defaultdict(set)
    shingle_sets = {}
    for row in blogs:
        grams = shingles(row.get("body") or "")
        shingle_sets[row["id"]] = grams
        for gram in grams:
            index[gram].add(row["id"])
    candidates = set()
    for docs in index.values():
        if 2 <= len(docs) <= 12:
            ids = sorted(docs)
            for i, left in enumerate(ids):
                for right in ids[i + 1:]:
                    candidates.add((left, right))
    near = []
    for left, right in candidates:
        a, b = shingle_sets[left], shingle_sets[right]
        if not a or not b:
            continue
        score = len(a & b) / min(len(a), len(b))
        if score >= 0.55:
            near.append({"left": left, "right": right, "overlap": round(score, 3)})
    near.sort(key=lambda item: -item["overlap"])

    ending = Counter()
    transcriptish = []
    for row in blogs:
        flags = ending_flags(row.get("body") or "")
        for name, hit in flags.items():
            if hit:
                ending[name] += 1
        title = (row.get("title") or row.get("instruction") or "")
        body = row.get("body") or ""
        if re.search(r"\btranscript\b|\bfull video\b", title + " " + body[:240], re.I):
            transcriptish.append(row["id"])

    visited = [row["row_id"] for row in plan]
    visit_counts = Counter(visited)
    task_of = {row["id"]: (row["task"] if row["task"] != "complete_short" else row["source"]) for row in train}
    source_of = {row["id"]: row.get("source_document_id") for row in train}
    family = Counter()
    for row_id, count in visit_counts.items():
        family[source_of.get(row_id)] += count
    article_ids = {row["id"] for row in train if row["task"] == "complete_article"}
    admitted_train_blogs = {row["id"] for row in blogs}
    # execution ids may be task ids, not document ids. Map source_document_id.
    visited_blog_docs = {source_of[row["id"]] for row in train if row["task"] == "complete_article"}
    unseen_blogs = [row for row in blogs if row["id"] not in visited_blog_docs]
    unseen_blogs.sort(key=lambda row: -len((row.get("body") or "").split()))

    anecdote_docs = train_phrase_docs["so_i_had"] | train_phrase_docs["echosign"]
    anecdote_visits = 0
    anecdote_tokens = 0
    for row in train:
        doc = row.get("source_document_id") or row["id"]
        if doc in anecdote_docs or phrase_hit(row.get("output") or "")["so_i_had"] or phrase_hit(row.get("output") or "")["echosign"]:
            anecdote_visits += 1
            anecdote_tokens += int(row.get("supervised_tokens") or 0)

    generation = {}
    for name, path in GENERATIONS.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["rows"] if isinstance(payload, dict) and "rows" in payload else payload
        counts = Counter()
        for row in rows:
            arm = row.get("arm")
            stratum = row.get("stratum") or row.get("medium")
            text = row.get("answer") or ""
            hits = phrase_hit(text)
            for phrase, hit in hits.items():
                if hit:
                    counts[f"{arm}:{stratum}:{phrase}"] += 1
            counts[f"{arm}:{stratum}:n"] += 1
        generation[name] = dict(counts)

    report = {
        "train_visits": len(train),
        "task_counts": dict(by_task),
        "phrase_visits": dict(train_phrase),
        "phrase_unique_source_docs": {name: len(ids) for name, ids in train_phrase_docs.items()},
        "phrase_supervised_tokens": dict(train_phrase_tokens),
        "supervised_tokens_total": sum(int(row.get("supervised_tokens") or 0) for row in train),
        "anecdote_visits": anecdote_visits,
        "anecdote_supervised_tokens": anecdote_tokens,
        "train_blogs_admitted": len(blogs),
        "visited_complete_article_docs": len(visited_blog_docs),
        "unseen_train_blogs": len(unseen_blogs),
        "unseen_longest_words": [(row["id"], len((row.get("body") or "").split())) for row in unseen_blogs[:8]],
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_extra_docs": sum(len(ids) - 1 for ids in exact_groups),
        "shared_opening_groups": len(prefix_groups),
        "near_duplicate_pairs_at_0_55": len(near),
        "near_duplicate_examples": near[:12],
        "ending_flags_in_train_blogs": dict(ending),
        "transcript_like_train_blogs": len(transcriptish),
        "transcript_like_examples": transcriptish[:12],
        "unique_training_rows": len(visit_counts),
        "rows_visited_more_than_once": sum(count > 1 for count in visit_counts.values()),
        "max_visits_of_one_row": max(visit_counts.values()),
        "source_families_with_3_visits": sum(count >= 3 for count in family.values()),
        "generation_phrase_counts": generation,
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key not in {"near_duplicate_examples", "generation_phrase_counts"}}, indent=2))
    print("GENERATION")
    print(json.dumps(generation, indent=2))


if __name__ == "__main__":
    main()
