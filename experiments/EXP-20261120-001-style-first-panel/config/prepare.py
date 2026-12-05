"""Freeze the style-first panel and calibrate the complementary metrics.

No model is loaded. The untouched blog test file is not read into a prompt.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BOOT_SEED,
    CAL_N,
    CLEAN,
    CONFIRM_N,
    DEV_N,
    EXEMPLAR_WORDS,
    EXP,
    FLEXIBLE_FORMAT,
    GENERIC,
    GOLD,
    LEDGER,
    MAX_NEW_TOKENS,
    MIN_UNIQUE_EXEMPLARS,
    ONE_LINE,
    PERSONA,
    PRIOR_GEN,
    SEED_BASE,
    STYLE_MARGIN,
    TEST_SAMPLE,
    TYPICAL_POOL,
    VAL_SAMPLE,
    adjacent_coherence,
    char_distance,
    char_grams,
    content_words,
    first_words,
    jaccard,
    load_profiles,
    mean_vector,
    move_label,
    october_bundle,
    paired,
    pairwise_style,
    read_jsonl,
    sentences,
    sha256_file,
    sha256_text,
    shared_ngram,
    style_distance,
    title_recall,
    tokens,
    transition_counts,
    transition_distance,
    word_count,
    write_json,
    write_jsonl,
)
from host_finetune.voice_distance import style_features  # noqa: E402


def load_cleaned() -> dict[int, dict]:
    rows = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if line.strip():
                rows[index] = json.loads(line)
    return rows


def articles(cleaned: dict[int, dict]) -> list[dict]:
    found = []
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("disposition") != "admitted":
            continue
        if row.get("authorship") != "ordinary_source_record" or not row.get("group_id"):
            continue
        if row.get("split") not in {"train", "validation", "test"}:
            continue
        line = row.get("source_line")
        if not line or int(line) not in cleaned:
            continue
        body = (cleaned[int(line)].get("content") or "").strip()
        title = (row.get("title") or cleaned[int(line)].get("title") or "").strip()
        if word_count(body) < 80 or not title:
            continue
        found.append(
            {
                "id": row["id"],
                "group_id": row["group_id"],
                "split": row["split"],
                "title": title,
                "body": body,
                "words": word_count(body),
                "stratum": "dear_saastr" if title.lower().startswith("dear saastr") else "conventional",
            }
        )
    return found


def ids_of(path: Path) -> set[str]:
    return {row["id"] for row in read_jsonl(path) if row.get("id")}


def gold_titles() -> set[str]:
    return {
        (row.get("topic") or "").strip().lower()
        for row in read_jsonl(GOLD)
        if (row.get("topic") or "").strip()
    }


def take_distinct(pool: list[dict], n: int, blocked_titles: list[str], limit: float) -> list[dict]:
    dear = [row for row in pool if row["stratum"] == "dear_saastr"]
    other = [row for row in pool if row["stratum"] != "dear_saastr"]
    chosen: list[dict] = []
    titles = list(blocked_titles)

    def ok(row: dict) -> bool:
        words = content_words(row["title"])
        return all(jaccard(words, content_words(title)) <= limit for title in titles)

    while len(chosen) < n and (dear or other):
        bucket = dear if len([row for row in chosen if row["stratum"] == "dear_saastr"]) <= len(
            [row for row in chosen if row["stratum"] != "dear_saastr"]
        ) else other
        if not bucket:
            bucket = dear or other
        pick = next((row for row in bucket if ok(row)), None)
        if pick is None:
            break
        bucket.remove(pick)
        chosen.append(pick)
        titles.append(pick["title"])
    return chosen


def persona_block() -> str:
    profile = json.loads(PERSONA.read_text(encoding="utf-8"))
    vocab = profile.get("vocabulary_tendencies", {})
    structure = profile.get("structure_patterns", {})
    framing = profile.get("favorite_framing", {})
    themes = profile.get("favorite_themes", {})
    meta = profile.get("meta", {})
    top_words = ", ".join(vocab.get("top_50_content_words", [])[:15])
    starters = ", ".join(structure.get("common_sentence_starters_bigrams", [])[:8])
    framing_phrases = ", ".join(framing.get("favorite_framing_phrases", [])[:10])
    theme_list = themes.get("top_content_words_and_bigrams", [])[:10]
    theme_examples = ", ".join(str(item) for item in theme_list) if theme_list else "B2B SaaS, GTM, fundraising"
    source_hint = meta.get("source", "Jason Lemkin — operator voice")
    lines = [
        f"You are writing in the persona of {source_hint}.",
        "Emulate: direct, experienced B2B / SaaS operator tone; concrete metrics and examples.",
        f"Vocabulary tendencies: {top_words}.",
        f"Sentence openers to echo (sparingly): {starters}.",
        f"Framing phrases: {framing_phrases}.",
        f"Themes to lean on: {theme_examples}.",
        "Favor clarity and specificity over generic hype.",
    ]
    return "\n".join(lines)


def habit_report(train: list[dict]) -> dict:
    generic = GENERIC.format(title="enterprise sales hiring")
    names = (
        ("contractions_per_100w", "Use contractions near the training-essay rate of {value:.1f} per 100 words."),
        ("second_person_per_100w", "Address the reader as you near the training-essay rate of {value:.1f} per 100 words."),
        ("questions_per_100w", "Ask questions near the training-essay rate of {value:.1f} per 100 words."),
        ("tradeoff_cues_per_100w", "Mark a tradeoff, using but, however, or instead, near the training-essay rate of {value:.1f} per 100 words."),
        ("words_per_sentence", "Keep sentences near the training-essay length of {value:.0f} words."),
    )
    generic_features = style_features(generic)
    feature_rows = [style_features(row["body"]) for row in train]
    lines = []
    measured = []
    for name, template in names:
        values = sorted(row[name] for row in feature_rows)
        median = values[len(values) // 2]
        cutoff = max(1.5 * generic_features[name], 0.5)
        kept = median >= cutoff
        if kept:
            lines.append(template.format(value=median))
        measured.append(
            {
                "feature": name,
                "train_median": median,
                "generic": generic_features[name],
                "cutoff": cutoff,
                "kept": kept,
            }
        )
    openings = sum("?" in " ".join(sentences(row["body"])[:3]) for row in train)
    opening_rate = openings / len(train) if train else 0.0
    if opening_rate >= 0.40:
        lines.append("If the topic is a question, put a question in the opening.")
    measured.append({"feature": "question_in_first_three_sentences", "train_rate": opening_rate, "cutoff": 0.40, "kept": opening_rate >= 0.40})
    return {"lines": lines, "measured": measured}


def eliciting_prompt(title: str, habits: list[str]) -> str:
    body = "\n".join(f"- {line}" for line in habits)
    return (
        f"Write a blog post about: {title}\n\n"
        "Use only these writing habits measured on the author's training essays:\n"
        f"{body}\n"
        "Do not add a title line, a TLDR, required headings, hashtags, or a related-posts footer."
    )


def revision_template(habits: list[str]) -> str:
    body = "\n".join(f"- {line}" for line in habits)
    return (
        "Revise the draft below. Change only the writing habits listed here. "
        "Do not add companies, numbers, URLs, or events that are not already in the draft. "
        "Do not change the topic. Return only the revised draft.\n\n"
        f"Habits:\n{body}\n\nDraft:\n{{draft}}"
    )


def rank_typical(train: list[dict], style_profile: dict) -> list[dict]:
    ranked = []
    for row in train:
        if row["words"] < EXEMPLAR_WORDS:
            continue
        distance = style_distance(row["body"], style_profile)
        if distance is None:
            continue
        ranked.append({**row, "style_distance": distance})
    ranked.sort(key=lambda row: (row["style_distance"], row["id"]))
    return ranked


def select_exemplar(title: str, pool: list[dict]) -> dict:
    title_words = content_words(title)
    def overlap(row: dict) -> float:
        return jaccard(title_words, content_words(row["title"] + " " + first_words(row["body"], 40)))
    return min(pool, key=lambda row: (overlap(row), row["style_distance"], row["id"]))


def topic_match(body: str, train: list[dict]) -> dict:
    words = content_words(body)
    return max(train, key=lambda row: (jaccard(words, content_words(row["body"])), row["id"]))


def gram_outside_title(instruction: str, body: str, title: str, n: int) -> bool:
    title_words = [word.lower() for word in title.split()]
    title_grams = {tuple(title_words[i : i + n]) for i in range(max(len(title_words) - n + 1, 0))}
    left = [word.lower() for word in instruction.split()]
    right = [word.lower() for word in body.split()]
    right_grams = {tuple(right[i : i + n]) for i in range(max(len(right) - n + 1, 0))}
    for index in range(max(len(left) - n + 1, 0)):
        gram = tuple(left[index : index + n])
        if gram in right_grams and gram not in title_grams:
            return True
    return False


def reverse_instruction(title: str, body: str) -> str:
    audience = (
        "a SaaS founder who asked this question"
        if title.lower().startswith("dear saastr")
        else "a B2B SaaS operator"
    )
    labels = [move_label(sentence) for sentence in sentences(body)]
    compressed: list[str] = []
    for label in labels:
        if not compressed or compressed[-1] != label:
            compressed.append(label)
    counts = Counter(content_words(body))
    top = sorted(counts, key=lambda word: (-counts[word], word))[:8]
    bag = ", ".join(sorted(top))
    structure = " then ".join(compressed[:6]) if compressed else "paragraphs"
    return (
        f"Write a blog post for {audience} about: {title}\n"
        f"Intended argument: take a position on that topic. Unordered topic words: {bag}.\n"
        f"Rhetorical structure: {structure}.\n"
        "Do not quote a source passage."
    )


def component_row(name: str, rows: list[dict], key: str, authentic_better: str) -> dict:
    diffs = []
    for row in rows:
        left, right = row["authentic"].get(key), row["other"].get(key)
        if left is None or right is None:
            continue
        diffs.append(float(left) - float(right))
    summary = paired(diffs)
    separates = False
    if summary.get("ci_high") is not None:
        if authentic_better == "lower":
            separates = summary["ci_high"] < 0
        elif authentic_better == "higher":
            separates = summary["ci_low"] > 0
    summary["metric"] = name
    summary["authentic_better_when"] = authentic_better
    summary["separates_authentic"] = separates
    return summary


def score_text(text: str, title: str, style_profile, perspective_profile, char_centroid, move_centroid) -> dict:
    row = october_bundle(text, style_profile, perspective_profile)
    row.update(
        {
            "char_distance": char_distance(text, char_centroid),
            "transition_distance": transition_distance(text, move_centroid),
            "title_recall": title_recall(title, text),
            "title_jaccard": jaccard(content_words(title), content_words(text)),
        }
    )
    return row


def main() -> None:
    cleaned = load_cleaned()
    rows = articles(cleaned)
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation" and row["words"] >= 180]
    blocked_ids = ids_of(VAL_SAMPLE) | ids_of(TEST_SAMPLE)
    prior_ids = {row.get("source_id") for row in read_jsonl(PRIOR_GEN) if row.get("arm") == "checkpoint_250"}
    blocked_ids |= {item for item in prior_ids if item}
    gold = gold_titles()
    train_groups = {row["group_id"] for row in rows if row["split"] == "train"}
    test_groups = {row["group_id"] for row in rows if row["split"] == "test"}
    eligible = [
        row for row in validation
        if row["id"] not in blocked_ids
        and row["title"].strip().lower() not in gold
        and row["group_id"] not in train_groups
        and row["group_id"] not in test_groups
    ]
    eligible.sort(key=lambda row: row["id"])
    dev = take_distinct(eligible, DEV_N, [], 0.25)
    confirm = take_distinct([row for row in eligible if row["id"] not in {item["id"] for item in dev}], CONFIRM_N, [row["title"] for row in dev], 0.25)
    used = {row["id"] for row in dev + confirm}
    calibration = take_distinct(
        [row for row in eligible if row["id"] not in used],
        CAL_N,
        [row["title"] for row in dev + confirm],
        0.25,
    )
    if len(dev) != DEV_N or len(confirm) != CONFIRM_N or len(calibration) < 12:
        raise RuntimeError(f"panel sizes dev={len(dev)} confirm={len(confirm)} cal={len(calibration)}")
    if {row["group_id"] for row in dev + confirm + calibration} & (train_groups | test_groups):
        raise RuntimeError("a selected family is not validation-only")

    style_profile, perspective_profile, refs = load_profiles()
    habit_info = habit_report(train)
    habits = habit_info["lines"]
    if not habits:
        raise RuntimeError(f"style-eliciting habits did not clear the measurement bar: {habit_info['measured']}")
    persona = persona_block()
    revision = revision_template(habits)
    sample = train[:20]
    for line in habits:
        if any(shared_ngram(line, row["body"], 8) for row in sample):
            raise RuntimeError("a habit line copies an 8-word training span")

    ranked = rank_typical(train, style_profile)
    pool = ranked[:TYPICAL_POOL]
    audit_rows = []
    for row in calibration:
        exemplar = select_exemplar(row["title"], pool)
        topical = topic_match(row["body"], train)
        audit_rows.append(
            {
                "id": row["id"],
                "exemplar_id": exemplar["id"],
                "topic_id": topical["id"],
                "exemplar_group": exemplar["group_id"],
                "same_family": exemplar["group_id"] == row["group_id"],
                "exemplar_content_jaccard": jaccard(content_words(row["body"]), content_words(exemplar["body"])),
                "topic_content_jaccard": jaccard(content_words(row["body"]), content_words(topical["body"])),
                "exemplar_style_to_article": pairwise_style(row["body"], exemplar["body"], style_profile),
                "topic_style_to_article": pairwise_style(row["body"], topical["body"], style_profile),
                "exemplar_profile_distance": exemplar["style_distance"],
            }
        )
    unique = len({row["exemplar_id"] for row in audit_rows})
    content_gap = paired(
        [row["exemplar_content_jaccard"] - row["topic_content_jaccard"] for row in audit_rows]
    )
    style_gap = paired(
        [
            row["exemplar_style_to_article"] - row["topic_style_to_article"]
            for row in audit_rows
            if row["exemplar_style_to_article"] is not None and row["topic_style_to_article"] is not None
        ]
    )
    e_ok = (
        unique >= MIN_UNIQUE_EXEMPLARS
        and not any(row["same_family"] for row in audit_rows)
        and content_gap.get("ci_high") is not None
        and content_gap["ci_high"] < 0
        and style_gap.get("ci_high") is not None
        and style_gap["ci_high"] < 0
    )
    exemplar_audit = {
        "rule": "E runs only if calibration picks at least 6 distinct train essays, every pick is a different source family from its article, content overlap is lower than title-body topic match, and pairwise October-feature distance to the held-out article is lower than that topic match. The selector sees the title, not the article.",
        "unique_exemplars": unique,
        "calibration_n": len(audit_rows),
        "content_jaccard_gap_exemplar_minus_topic": content_gap,
        "pairwise_style_gap_exemplar_minus_topic": style_gap,
        "validated": e_ok,
        "rows": audit_rows,
    }

    char_centroid = mean_vector([char_grams(row["body"]) for row in train[:400]])
    move_centroid = mean_vector(
        [
            {key: value / (sum(transition_counts(row["body"]).values()) or 1) for key, value in transition_counts(row["body"]).items()}
            for row in train[:400]
        ]
    )
    comparisons = []
    for index, row in enumerate(calibration):
        swapped = calibration[(index + 1) % len(calibration)]
        variants = {
            "shuffled": " ".join(random.Random(SEED_BASE + index).sample(sentences(row["body"]), len(sentences(row["body"])))),
            "generic": GENERIC.format(title=row["title"]),
            "truncated": first_words(row["body"], 80),
            "repeated_opening": " ".join([first_words(row["body"], 40)] * 5),
            "topic_swap": swapped["body"],
        }
        authentic = score_text(row["body"], row["title"], style_profile, perspective_profile, char_centroid, move_centroid)
        for name, text in variants.items():
            other = score_text(text, row["title"], style_profile, perspective_profile, char_centroid, move_centroid)
            other["copy_span_vs_source"] = __import__(
                "host_finetune.train_only_index", fromlist=["longest_shared_word_span"]
            ).longest_shared_word_span(text, row["body"])
            comparisons.append({"degradation": name, "id": row["id"], "authentic": authentic, "other": other})

    prior_by_id = {
        row["source_id"]: row for row in read_jsonl(PRIOR_GEN) if row.get("arm") == "checkpoint_250" and row.get("answer")
    }
    by_id = {row["id"]: row for row in rows}
    prior_pairs = []
    for source_id, generated in prior_by_id.items():
        article = by_id.get(source_id)
        if article is None or article["split"] != "validation":
            continue
        prior_pairs.append(
            {
                "degradation": "checkpoint_250_prior",
                "id": source_id,
                "authentic": score_text(article["body"], article["title"], style_profile, perspective_profile, char_centroid, move_centroid),
                "other": score_text(generated["answer"], article["title"], style_profile, perspective_profile, char_centroid, move_centroid),
            }
        )
    metric_specs = (
        ("october_style", "lower"),
        ("october_style_100", "lower"),
        ("october_style_200", "lower"),
        ("october_perspective", "lower"),
        ("char_distance", "lower"),
        ("transition_distance", "lower"),
        ("title_recall", "higher"),
        ("adjacent_coherence", "higher"),
        ("repeated_sentence_rate", "lower"),
    )
    calibration_summary = {}
    for degradation in ("shuffled", "generic", "truncated", "repeated_opening", "topic_swap", "checkpoint_250_prior"):
        subset = [row for row in comparisons + prior_pairs if row["degradation"] == degradation]
        calibration_summary[degradation] = {
            "n": len(subset),
            "metrics": [component_row(name, subset, name, direction) for name, direction in metric_specs],
        }

    def blind_agreement(subset: list[dict], key: str) -> dict:
        judged = 0
        agree = 0
        for row in subset:
            october = row["authentic"].get("october_style"), row["other"].get("october_style")
            other = row["authentic"].get(key), row["other"].get(key)
            if None in october or None in other:
                continue
            if abs(october[0] - october[1]) <= STYLE_MARGIN or abs(other[0] - other[1]) <= STYLE_MARGIN:
                continue
            judged += 1
            october_picks_authentic = october[0] < october[1]
            other_picks_authentic = other[0] < other[1]
            agree += int(october_picks_authentic == other_picks_authentic)
        return {"decisive_pairs": judged, "agreements": agree, "agreement_rate": (agree / judged) if judged else None}

    preference = {
        name: blind_agreement(comparisons + prior_pairs, name)
        for name in ("char_distance", "transition_distance", "october_style_200", "october_perspective")
    }

    rng = random.Random(SEED_BASE)
    audit_train = train[:]
    rng.shuffle(audit_train)
    audit_train = audit_train[:40]
    instruction_rows = []
    for row in audit_train:
        instruction = reverse_instruction(row["title"], row["body"])
        control = ONE_LINE.format(title=row["title"])
        instruction_rows.append(
            {
                "id": row["id"],
                "split": row["split"],
                "treatment_copies_8": gram_outside_title(instruction, row["body"], row["title"], 8),
                "treatment_copies_12": gram_outside_title(instruction, row["body"], row["title"], 12),
                "control_copies_8_outside_title": gram_outside_title(control, row["body"], row["title"], 8),
                "instruction": instruction,
            }
        )
    instruction_fail = sum(row["treatment_copies_8"] for row in instruction_rows)
    reverse_audit = {
        "n": len(instruction_rows),
        "split": "train",
        "treatment_8gram_failures": instruction_fail,
        "ready_to_freeze": instruction_fail == 0 and len(instruction_rows) == 40,
        "constructor": "title, rule-based audience, alphabetical high-frequency content words, compressed rhetorical-move sequence. No sentence from the article is copied by the constructor.",
        "rows": instruction_rows,
    }

    def pack(stage: str, items: list[dict], start: int) -> list[dict]:
        packed = []
        for offset, row in enumerate(items):
            title = row["title"]
            conditions = {
                "A": ONE_LINE.format(title=title),
                "B": ONE_LINE.format(title=title) + "\n\n" + persona,
                "C": ONE_LINE.format(title=title) + "\n\n" + FLEXIBLE_FORMAT,
                "D": eliciting_prompt(title, habits),
            }
            exemplar = None
            if e_ok:
                chosen = select_exemplar(title, pool)
                excerpt = first_words(chosen["body"], EXEMPLAR_WORDS)
                conditions["E"] = (
                    ONE_LINE.format(title=title)
                    + "\n\nStyle exemplar from a different essay. Do not copy 8 or more consecutive words from it.\n"
                    + excerpt
                )
                exemplar = {"id": chosen["id"], "group_id": chosen["group_id"], "words": EXEMPLAR_WORDS}
            packed.append(
                {
                    "stage": stage,
                    "prompt_id": f"{stage}_{offset + 1:02d}",
                    "source_id": row["id"],
                    "group_id": row["group_id"],
                    "stratum": row["stratum"],
                    "title": title,
                    "seed": start + offset,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "conditions": conditions,
                    "exemplar": exemplar,
                }
            )
        return packed

    topics = pack("dev", dev, SEED_BASE) + pack("confirm", confirm, SEED_BASE + 100)
    targets = [
        {"id": row["id"], "group_id": row["group_id"], "split": row["split"], "title": row["title"], "body": row["body"], "stage_role": role}
        for role, group in (("dev", dev), ("confirm", confirm), ("calibration", calibration))
        for row in group
    ]
    rules = {
        "primary": "October full-draft style, condition minus A. Select only if the paired mean is at most -0.05 and the 95% interval lies below zero.",
        "style_margin": STYLE_MARGIN,
        "guard_length": "First-200-word October style interval must not lie entirely above +0.05.",
        "guard_topic": "Title-content recall interval must not lie entirely below -0.10.",
        "guard_copy": "A selected condition fails if its median shared word span with the held-out article or with the added prompt text is 12 or more.",
        "selection": "At most one condition. The largest style improvement that passes the guards. Confirmation uses that condition and A on the frozen confirm topics, scored once.",
        "no_combined_score": True,
        "retrieval": False,
        "decoding": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "max_new_tokens": MAX_NEW_TOKENS, "seed_rule": "one seed per topic, shared across conditions"},
        "e_included": e_ok,
        "revision_template": revision,
        "habits": habits,
    }
    write_jsonl(EXP / "FROZEN_TOPICS.jsonl", topics)
    write_jsonl(EXP / "raw" / "targets.jsonl", targets)
    write_json(EXP / "FROZEN_RULES.json", rules)
    write_json(EXP / "metrics" / "exemplar_audit.json", exemplar_audit)
    write_json(EXP / "metrics" / "calibration.json", {"degradations": calibration_summary, "blind_agreement_with_october_style": preference})
    write_json(EXP / "metrics" / "reverse_instruction_audit.json", reverse_audit)
    write_json(
        EXP / "metrics" / "data_identity.json",
        {
            "ledger_sha256": sha256_file(LEDGER),
            "cleaned_blog_sha256": sha256_file(CLEAN),
            "persona_sha256": sha256_file(PERSONA),
            "gold_sha256": sha256_file(GOLD),
            "gold_used_for_generation": False,
            "frozen_test_ids_excluded": len(ids_of(TEST_SAMPLE)),
            "october_reference_posts": len(refs),
            "train_pool": len(train),
            "dev_ids": [row["id"] for row in dev],
            "confirm_ids": [row["id"] for row in confirm],
            "persona_sha256_text": sha256_text(persona),
            "habits_sha256": sha256_text("\n".join(habits)),
            "habit_measurements": habit_info["measured"],
        },
    )
    print(
        json.dumps(
            {
                "dev": len(dev),
                "confirm": len(confirm),
                "calibration": len(calibration),
                "habits": len(habits),
                "e_validated": e_ok,
                "unique_exemplars": unique,
                "reverse_ready": reverse_audit["ready_to_freeze"],
                "reverse_failures": instruction_fail,
            }
        )
    )


if __name__ == "__main__":
    main()
