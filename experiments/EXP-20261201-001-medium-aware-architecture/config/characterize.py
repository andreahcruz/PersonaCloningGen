"""Authentic medium census from the training corpus. Does not generate or train.

Validation bodies and the reserved blog families are not loaded into profiles.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoTokenizer

from common import (
    BASE,
    CAMPAIGN,
    CLEANED,
    EXECUTION,
    EXP,
    PAIRS,
    REVISION,
    application_instruction,
    candidate_ceiling,
    historical_instruction,
    load_panel,
    quantiles,
    sha256_text,
)
from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
)

SENTENCE_RE = re.compile(r"[.!?…]+")
WORD_RE = re.compile(r"\S+")
HEADING_RE = re.compile(r"(?m)^#{1,3}\s+\S")
BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\S")
QUESTION_RE = re.compile(r"\?")
CAPS_RE = re.compile(r"\b[A-Z]{3,}\b")
QA_RE = re.compile(r"(?m)^(?:Q:|Question:)\s")


def blog_kind(title: str, content: str) -> str:
    head = (title or "").strip().casefold()
    body = (content or "").lstrip()
    folded = body.casefold()
    if head.startswith("dear saastr") or folded.startswith("dear saastr"):
        return "dear_saastr"
    if QA_RE.search(body[:800]) or folded.startswith("q:"):
        return "qa_article"
    if len(QA_RE.findall(body)) >= 2:
        return "qa_article"
    return "conventional"


def title_from_instruction(instruction: str) -> str:
    marker = "about:"
    if marker not in instruction:
        return ""
    tail = instruction.split(marker, 1)[1].strip()
    if tail.startswith("Previous section"):
        return ""
    cut = tail.split(" Previous section ending:", 1)[0]
    return cut.strip().strip('"')


def surface(text: str) -> dict:
    raw = text or ""
    words = WORD_RE.findall(raw)
    paragraphs = [part for part in re.split(r"\n\s*\n", raw) if part.strip()]
    lines = [line for line in raw.splitlines() if line.strip()]
    sentences = [part for part in SENTENCE_RE.split(raw) if part.strip()]
    stripped = raw.strip()
    first_end = re.search(r"[.!?…]", stripped)
    n_words = max(len(words), 1)
    return {
        "chars": len(raw),
        "words": len(words),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
        "lines": len(lines),
        "questions": raw.count("?"),
        "exclamations": raw.count("!"),
        "ellipsis": raw.count("...") + raw.count("…"),
        "emdash": raw.count("—") + raw.count("–"),
        "caps": len(CAPS_RE.findall(raw)),
        "heading": bool(HEADING_RE.search(raw)),
        "bullet": bool(BULLET_RE.search(raw)),
        "opens_question": bool(first_end and first_end.group() == "?"),
        "closes_question": bool(re.search(r"[?][\"'”’)\]]*$", stripped)),
        "closes_stop": bool(stripped) and stripped[-1] in ".!?\"'”’)",
        "first_person": len(re.findall(r"\b(?:I|we|my|our|I['’]m|we['’]re|I['’]ve)\b", raw)),
        "second_person": len(re.findall(r"\b(?:you|your|you['’]re|you['’]ve)\b", raw, flags=re.I)),
        "but": len(re.findall(r"\b(?:but|however)\b", raw, flags=re.I)),
        "contraction": len(re.findall(r"\b\w+['’]\w+\b", raw)),
        "n_words": n_words,
    }


class Bucket:
    def __init__(self) -> None:
        self.chars: list[int] = []
        self.words: list[int] = []
        self.tokens: list[int] = []
        self.sentences: list[int] = []
        self.paragraphs: list[int] = []
        self.lines: list[int] = []
        self.flags: Counter = Counter()
        self.sums: Counter = Counter()

    def add(self, features: dict, n_tokens: int) -> None:
        self.chars.append(features["chars"])
        self.words.append(features["words"])
        self.tokens.append(n_tokens)
        self.sentences.append(features["sentences"])
        self.paragraphs.append(features["paragraphs"])
        self.lines.append(features["lines"])
        for key in ("heading", "bullet", "opens_question", "closes_question", "closes_stop"):
            if features[key]:
                self.flags[key] += 1
        for key in ("questions", "exclamations", "ellipsis", "emdash", "caps", "first_person", "second_person", "but", "contraction"):
            self.sums[key] += features[key]
        self.sums["words"] += features["n_words"]

    def report(self) -> dict:
        n = len(self.words)
        word_total = max(self.sums["words"], 1)
        def rate(key: str) -> float:
            return round(self.flags[key] / n, 4) if n else 0.0
        def per_100(key: str) -> float:
            return round(100 * self.sums[key] / word_total, 3)
        token_stats = quantiles(self.tokens)
        ceiling = candidate_ceiling(token_stats)
        above = sum(value > ceiling for value in self.tokens) / n if n and ceiling else None
        return {
            "n": n,
            "characters": quantiles(self.chars),
            "words": quantiles(self.words),
            "tokens": token_stats,
            "sentences": quantiles(self.sentences),
            "paragraphs": quantiles(self.paragraphs),
            "nonempty_lines": quantiles(self.lines),
            "share_with_heading": rate("heading"),
            "share_with_bullet_or_list": rate("bullet"),
            "share_opening_question": rate("opens_question"),
            "share_closing_question": rate("closes_question"),
            "share_terminal_punctuation": rate("closes_stop"),
            "questions_per_100w": per_100("questions"),
            "exclamations_per_100w": per_100("exclamations"),
            "ellipsis_per_100w": per_100("ellipsis"),
            "emdash_per_100w": per_100("emdash"),
            "caps_runs_per_100w": per_100("caps"),
            "first_person_per_100w": per_100("first_person"),
            "second_person_per_100w": per_100("second_person"),
            "but_however_per_100w": per_100("but"),
            "contractions_per_100w": per_100("contraction"),
            "output_ceiling_candidate_tokens": ceiling,
            "share_above_candidate_ceiling": None if above is None else round(above, 4),
        }


def token_lengths(tokenizer, texts: list[str]) -> list[int]:
    if not texts:
        return []
    lengths = []
    for start in range(0, len(texts), 64):
        chunk = texts[start:start + 64]
        encoded = tokenizer(chunk, add_special_tokens=False, padding=False, truncation=False)
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def fill(tokenizer, texts: list[str], char_limit: int | None = None) -> dict:
    bucket = Bucket()
    for text, n_tokens in zip(texts, token_lengths(tokenizer, texts)):
        bucket.add(surface(text), n_tokens)
    report = bucket.report()
    if char_limit and report["n"]:
        report["platform_char_limit"] = char_limit
        report["share_over_platform_char_limit"] = round(
            sum(value > char_limit for value in bucket.chars) / report["n"], 4,
        )
    return report


def stream_cleaned(path: Path, text_key: str, kind_for) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get(text_key) or "").strip()
            if not text:
                continue
            kind = kind_for(row, text)
            grouped.setdefault(kind, []).append(text)
    return grouped


def execution_rows() -> list[dict]:
    rows = []
    with EXECUTION.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prompt_audit(rows: list[dict], pairs_path: Path) -> dict:
    exact = Counter()
    stems = Counter()
    for row in rows:
        instruction = row.get("instruction") or ""
        key = (row.get("split"), row.get("source"), row.get("task"), instruction)
        exact[key] += 1
        stem = instruction.split("about:", 1)[0].strip()
        stems[(row.get("split"), row.get("source"), row.get("task"), stem)] += 1
    social = []
    for (split, source, task, instruction), count in sorted(exact.items()):
        if source in {"x", "linkedin"}:
            social.append({
                "split": split,
                "source": source,
                "task": task,
                "count": count,
                "instruction": instruction,
                "sha256": sha256_text(instruction),
            })
    stem_rows = [
        {"split": split, "source": source, "task": task, "stem": stem, "count": count}
        for (split, source, task, stem), count in sorted(stems.items())
        if source == "blog"
    ]
    pair_prompts = Counter()
    if pairs_path.is_file():
        with pairs_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("source") in {"x", "linkedin"}:
                    pair_prompts[(row.get("source"), row.get("prompt"))] += 1
    return {
        "execution_social_prompts": social,
        "execution_blog_stems": stem_rows,
        "dpo_pair_social_prompts": [
            {"source": source, "count": count, "prompt": prompt, "sha256": sha256_text(prompt)}
            for (source, prompt), count in sorted(pair_prompts.items())
        ],
        "x_train_unique_prompts": len({item["instruction"] for item in social if item["source"] == "x" and item["split"] == "train"}),
        "linkedin_train_unique_prompts": len({item["instruction"] for item in social if item["source"] == "linkedin" and item["split"] == "train"}),
    }


def assignment_counts() -> dict:
    counts = Counter()
    with DEFAULT_ASSIGNMENTS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            counts[(row.get("split"), row.get("source_platform"))] += 1
    return {
        f"{split}|{platform}": count
        for (split, platform), count in sorted(counts.items(), key=lambda item: (str(item[0][0]), str(item[0][1])))
    }


def profile_bundle(texts: list[str]) -> dict:
    if len(texts) < 2:
        return {"n": len(texts), "style": {}, "perspective": {}}
    return {
        "n": len(texts),
        "style": reference_profile(texts, STYLE_FEATURE_NAMES),
        "perspective": reference_profile(texts, PERSPECTIVE_FEATURE_NAMES),
    }


def compact_profile(name: str, report: dict, role: str) -> dict:
    words = report.get("words") or {}
    tokens = report.get("tokens") or {}
    chars = report.get("characters") or {}
    return {
        "name": name,
        "role": role,
        "n": report.get("n"),
        "characters_p50": (chars or {}).get("p50"),
        "words_p50": words.get("p50"),
        "words_p90": words.get("p90"),
        "tokens_p50": tokens.get("p50"),
        "tokens_p90": tokens.get("p90"),
        "tokens_p95": tokens.get("p95"),
        "sentences_p50": (report.get("sentences") or {}).get("p50"),
        "paragraphs_p50": (report.get("paragraphs") or {}).get("p50"),
        "lines_p50": (report.get("nonempty_lines") or {}).get("p50"),
        "share_over_platform_char_limit": report.get("share_over_platform_char_limit"),
        "share_with_heading": report.get("share_with_heading"),
        "share_with_bullet_or_list": report.get("share_with_bullet_or_list"),
        "share_opening_question": report.get("share_opening_question"),
        "share_closing_question": report.get("share_closing_question"),
        "share_terminal_punctuation": report.get("share_terminal_punctuation"),
        "questions_per_100w": report.get("questions_per_100w"),
        "first_person_per_100w": report.get("first_person_per_100w"),
        "second_person_per_100w": report.get("second_person_per_100w"),
        "but_however_per_100w": report.get("but_however_per_100w"),
        "contractions_per_100w": report.get("contractions_per_100w"),
        "output_ceiling_candidate_tokens": report.get("output_ceiling_candidate_tokens"),
        "share_above_candidate_ceiling": report.get("share_above_candidate_ceiling"),
        "full_distribution": report,
    }


def p99_step(token_stats: dict | None) -> int | None:
    if not token_stats:
        return None
    target = float(token_stats["p99"])
    for step in (64, 96, 128, 160, 192, 256, 384, 512, 768, 1024, 1536, 2008, 3072, 4096, 6144, 8192):
        if step >= target:
            return step
    return 8192


def build_contracts(profiles: dict) -> dict:
    """Output ceilings from authentic token distributions. Input budgets wait on the capacity run."""
    def row(name: str) -> dict:
        profile = profiles[name]
        full = profile["full_distribution"]
        return {
            "profile": name,
            "n": profile["n"],
            "tokens_p50": profile["tokens_p50"],
            "tokens_p95": profile["tokens_p95"],
            "tokens_p99": (full.get("tokens") or {}).get("p99"),
            "p95_ceiling_tokens": profile["output_ceiling_candidate_tokens"],
            "p99_ceiling_tokens": p99_step(full.get("tokens")),
            "share_above_p95_ceiling": profile["share_above_candidate_ceiling"],
            "platform_char_limit": (full.get("platform_char_limit")),
            "share_over_platform_char_limit": full.get("share_over_platform_char_limit"),
        }

    blog = row("train_blog_conventional")
    dear = row("train_blog_dear_saastr")
    qa = row("train_blog_qa")
    opening = row("train_blog_opening")
    continuation = row("train_blog_continuation")
    x_row = row("train_x")
    linkedin = row("train_linkedin")
    return {
        "status": "output ceilings from train-owned lengths; input budgets pending the capacity benchmark",
        "decoder": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.15,
            "top_k": None,
            "min_p": None,
            "typical_p": None,
            "min_new_tokens": None,
            "eos_token_ids": [128001, 128008, 128009],
            "do_sample": True,
            "note": "Retained until the smoke test meets its predefined rule.",
        },
        "placement": "Supplementary context goes in a system message. The user message stays the medium instruction. DEC-036.",
        "natural_eos": True,
        "minimum_length": None,
        "blog": {
            **blog,
            "instruction": application_instruction("blog", "{title}"),
            "instruction_role": "historical_control",
            "adopted_output_ceiling_tokens": 4096,
            "reason": "The train conventional p95 is inside 4096. The p99 tail is above 4096, so a higher ceiling stays conditional on the memory stress.",
            "formatting": "No required heading skeleton. Some posts use bullets. Most do not use markdown headings. Stop at a natural ending.",
            "validation": ["medium", "topic_coverage", "repetition", "incomplete_ending", "citation_artifact", "historical_blog_style_distance"],
        },
        "dear_saastr": {
            **dear,
            "instruction": application_instruction("blog", "{title}"),
            "instruction_role": "same historical blog instruction; separate length profile when the title starts with Dear SaaStr",
            "adopted_output_ceiling_tokens": dear["p99_ceiling_tokens"],
            "formatting": "Question-and-answer shape is common in the source. Do not add a blog heading template.",
            "validation": ["medium", "shorter_than_conventional_blog", "topic_coverage", "repetition", "incomplete_ending"],
        },
        "qa_article": {
            **qa,
            "instruction": application_instruction("blog", "{title}"),
            "instruction_role": "same historical blog instruction; small train count",
            "adopted_output_ceiling_tokens": qa["p99_ceiling_tokens"],
            "formatting": "Question and answer layout when the request is a question. Not a universal article skeleton.",
        },
        "x": {
            **x_row,
            "historical_instruction": historical_instruction("x", ""),
            "application_instruction": application_instruction("x", "{topic}"),
            "instruction_role": "application instruction is an experimental deviation; the historical control has one placeholder topic",
            "adopted_output_ceiling_tokens": x_row["p99_ceiling_tokens"],
            "reason": "The p95 post is under 96 tokens. The p99 tail is longer than that step and shorter than a blog, so the ceiling follows p99 rather than the 280-character platform limit.",
            "formatting": "One post. Line breaks are ordinary. Threads, headings, and blog sections are not the default.",
            "validation": ["medium_length", "topic_coverage", "repetition", "incomplete_ending", "not_a_blog"],
        },
        "linkedin": {
            **linkedin,
            "historical_instruction": historical_instruction("linkedin", ""),
            "application_instruction": application_instruction("linkedin", "{topic}"),
            "instruction_role": "application instruction is an experimental deviation; the historical control has one placeholder topic",
            "adopted_output_ceiling_tokens": linkedin["p99_ceiling_tokens"],
            "reason": "Train p99 is 760 tokens, so the ceiling is 768. The public character limit is about 3000 characters and is not the token ceiling.",
            "formatting": "Short paragraphs or a single block. Markdown headings and a forced list are not the empirical default.",
            "validation": ["medium_length", "topic_coverage", "repetition", "incomplete_ending", "not_a_blog"],
        },
        "opening": {
            **opening,
            "instruction": "Write only the opening section, in the style of Jason Lemkin, of a blog post about: {title}",
            "instruction_role": "historical trained task, not the default application request",
            "adopted_output_ceiling_tokens": opening["p99_ceiling_tokens"],
        },
        "continuation": {
            **continuation,
            "instruction_stem": "Continue this blog post in the style of Jason Lemkin about: {title}. Previous section ending: \"{quote}\"",
            "instruction_role": "historical trained task, not the default application request",
            "adopted_output_ceiling_tokens": min(continuation["p99_ceiling_tokens"] or 4096, 4096),
            "reason": "Continuations can be long. The ceiling stays at 4096 unless the memory stress shows a higher total sequence is reliable.",
        },
        "input_budget_tokens": None,
        "maximum_total_sequence_tokens": None,
    }


def markdown(summary: dict) -> str:
    profiles = summary["profiles"]
    prompts = summary["prompts"]
    lines = [
        "# Authentic medium characterization",
        "",
        "This census uses the cleaned source files and the executed multitask training file. It does not read the 376 reserved blog families or the consumed 64-title panel. Validation bodies were counted from split fields and were not used as style references.",
        "",
        "Token counts use the pinned Llama 3.1 tokenizer, revision "
        f"`{REVISION}`, without added special tokens. A candidate output ceiling is the smallest step on a fixed ladder that covers the token p95. It is not the maximum and it is not a platform character limit.",
        "",
        "## Training prompts",
        "",
        "X and LinkedIn each have one executed training instruction. The topic slot is a fixed placeholder, not the post's subject.",
        "",
    ]
    for item in prompts["execution_social_prompts"]:
        lines.append(
            f"- {item['split']} {item['source']} {item['task']}: {item['count']} rows, `{item['instruction']}`"
        )
    lines.extend([
        "",
        f"Unique train prompts: X {prompts['x_train_unique_prompts']}, LinkedIn {prompts['linkedin_train_unique_prompts']}.",
        "",
        "The DPO pair file repeats those same social prompts:",
        "",
    ])
    for item in prompts["dpo_pair_social_prompts"]:
        lines.append(f"- {item['source']}: {item['count']} rows, `{item['prompt']}`")
    lines.extend([
        "",
        "Blog instructions are topic-conditioned. Stems in the execution file:",
        "",
    ])
    for item in prompts["execution_blog_stems"]:
        lines.append(f"- {item['split']} {item['task']}: {item['count']} rows, stem `{item['stem']}`")
    lines.extend([
        "",
        "The application task for social posts asks for a requested topic. That is an experimental deviation from the historical control. The historical blog instruction already contains the title, so the blog control does not need that deviation.",
        "",
        f"Historical X control: `{historical_instruction('x', '')}`",
        f"Topic-conditioned X deviation: `{application_instruction('x', '{topic}')}`",
        f"Historical LinkedIn control: `{historical_instruction('linkedin', '')}`",
        f"Topic-conditioned LinkedIn deviation: `{application_instruction('linkedin', '{topic}')}`",
        f"Historical blog control: `{application_instruction('blog', '{title}')}`",
        "",
        "## What the distributions say",
        "",
        "Conventional blogs, Dear SaaStr posts, and other question-answer articles are separate. Openings and continuations are the supervised spans from the execution file, not a second scrape. X originals, replies, and reposts are separate. LinkedIn rows whose author field is not Jason Lemkin are reported apart from the training posts.",
        "",
        "Blank-line paragraph counts are usually one. Nonempty line counts are the better description of how these posts are broken up. Heading marks are rare. Bullet or numbered lines are common in only some blog subsets. Question marks occur inside posts more often than they open or close them. X character p95 sits on the 280-character platform limit, and a few percent of posts are longer; that character limit is not the token ceiling.",
        "",
        "| Medium | n | words p50 / p90 | tokens p50 / p95 | lines p50 | ceiling | headings | bullets | opens ? | closes ? | over char limit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, profile in profiles.items():
        lines.append(
            f"| {name} | {profile['n']} | {profile['words_p50']} / {profile['words_p90']} | "
            f"{profile['tokens_p50']} / {profile['tokens_p95']} | {profile['lines_p50']} | "
            f"{profile['output_ceiling_candidate_tokens']} | {profile['share_with_heading']} | "
            f"{profile['share_with_bullet_or_list']} | {profile['share_opening_question']} | "
            f"{profile['share_closing_question']} | {profile.get('share_over_platform_char_limit')} |"
        )
    gaps = summary["gaps"]
    lines.extend([
        "",
        "## Gaps between trained tasks and the application",
        "",
        gaps["narrative"],
        "",
        "## Evaluation reserves",
        "",
        summary["evaluation"]["narrative"],
        "",
        "Platform character limits are not token ceilings. X's public 280-character limit and LinkedIn's roughly 3,000-character limit are recorded beside the token distributions in `MEDIUM_PROFILES.json`.",
        "",
        "YouTube transcripts are present in the cleaned directory and absent from the executed multitask mixture. They are not a generation contract for this adapter.",
        "",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    panel = load_panel()
    blocked = {row["group_id"] for row in panel.values()}
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    tokenizer.model_max_length = 10**9
    print("tokenizer ready", flush=True)

    def blog_classifier(row, text):
        return "cleaned_" + blog_kind(row.get("title") or "", text)

    cleaned_blogs = stream_cleaned(CLEANED / "jasonlemkin_blog.jsonl", "content", blog_classifier)
    def x_classifier(row, text):
        del text
        if row.get("is_repost_or_quote"):
            return "cleaned_x_repost_or_quote"
        if row.get("is_reply"):
            return "cleaned_x_reply"
        return "cleaned_x_original"
    cleaned_x = stream_cleaned(CLEANED / "jasonlk_originals.jsonl", "text", x_classifier)
    cleaned_x.setdefault("cleaned_x_reply", [])
    cleaned_x.setdefault("cleaned_x_repost_or_quote", [])
    author_counts = Counter()
    format_counts = Counter()
    linkedin_groups = {
        "cleaned_linkedin_jason_post": [],
        "cleaned_linkedin_jason_other_format": [],
        "cleaned_linkedin_other_author": [],
    }
    with (CLEANED / "jasonlemkinlinkedin.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            author = str(row.get("author") or "")
            form = str(row.get("format") or "")
            author_counts[author] += 1
            format_counts[form] += 1
            text = str(row.get("content") or "").strip()
            if not text:
                continue
            if "lemkin" not in author.casefold():
                key = "cleaned_linkedin_other_author"
            elif form == "linkedin_post":
                key = "cleaned_linkedin_jason_post"
            else:
                key = "cleaned_linkedin_jason_other_format"
            linkedin_groups[key].append(text)
    youtube_counts = {}
    for name in ("jasonmlemkinyoutubetranscripts.jsonl", "saastryoutubetranscripts.jsonl"):
        count = 0
        with (CLEANED / name).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    count += 1
        youtube_counts[name] = count
    print("cleaned loaded", {key: len(value) for key, value in {**cleaned_blogs, **cleaned_x, **linkedin_groups}.items()}, flush=True)

    rows = execution_rows()
    train_texts = {
        "train_blog_conventional": [],
        "train_blog_dear_saastr": [],
        "train_blog_qa": [],
        "train_blog_opening": [],
        "train_blog_continuation": [],
        "train_x": [],
        "train_linkedin": [],
    }
    excluded_from_profiles = Counter()
    for row in rows:
        if row.get("split") != "train":
            continue
        if row.get("group_id") in blocked:
            excluded_from_profiles[row.get("source") + "|" + row.get("task")] += 1
            continue
        text = str(row.get("output") or "").strip()
        if not text:
            continue
        source = row.get("source")
        task = row.get("task")
        if source == "x" and task == "complete_short":
            train_texts["train_x"].append(text)
        elif source == "linkedin" and task == "complete_short":
            train_texts["train_linkedin"].append(text)
        elif source == "blog" and task == "opening":
            train_texts["train_blog_opening"].append(text)
        elif source == "blog" and task == "continuation":
            train_texts["train_blog_continuation"].append(text)
        elif source == "blog" and task == "complete_article":
            kind = blog_kind(title_from_instruction(row.get("instruction") or ""), text)
            train_texts["train_blog_" + ("qa" if kind == "qa_article" else kind)].append(text)

    reports = {}
    for name, texts in {**cleaned_blogs, **cleaned_x, **linkedin_groups, **train_texts}.items():
        print(f"tokens {name} n={len(texts)}", flush=True)
        limit = 280 if "_x_" in name or name.endswith("_x") else 3000 if "linkedin" in name else None
        reports[name] = fill(tokenizer, texts, limit)

    prompts = prompt_audit(rows, PAIRS)
    assignments = assignment_counts()
    october = load_reference_texts(40)
    profiles = {}
    for name, report in reports.items():
        role = "train_exposure" if name.startswith("train_") else "cleaned_source_census"
        profiles[name] = compact_profile(name, report, role)

    reference_profiles = {
        "october_blog_historical_evaluator": profile_bundle(october["blog"]),
        "october_linkedin_not_used_for_new_social_metric": {"n": len(october["linkedin"]), "stored": False},
        "october_x_not_used_for_new_social_metric": {"n": len(october["x"]), "stored": False},
        "train_blog_excluding_panel": profile_bundle(
            train_texts["train_blog_conventional"] + train_texts["train_blog_dear_saastr"] + train_texts["train_blog_qa"]
        ),
        "train_x": profile_bundle(train_texts["train_x"]),
        "train_linkedin": profile_bundle(train_texts["train_linkedin"]),
        "train_opening": profile_bundle(train_texts["train_blog_opening"]),
        "train_continuation": profile_bundle(train_texts["train_blog_continuation"]),
        "train_dear_saastr": profile_bundle(train_texts["train_blog_dear_saastr"]),
        "excluded_panel_families_from_train_profiles": dict(excluded_from_profiles),
        "panel_group_ids": sorted(blocked),
        "note": "Raw distances are not comparable across mediums. The October blog profile is the preserved historical evaluator. New social scores use the train X and LinkedIn profiles.",
    }
    validation_counts = Counter((row.get("source"), row.get("task"), row.get("split")) for row in rows if row.get("split") != "train")
    evaluation = {
        "execution_non_train": [
            {"source": source, "task": task, "split": split, "n": count}
            for (source, task, split), count in sorted(validation_counts.items())
        ],
        "october_assignment_counts": assignments,
        "independent_blog_reserve": "376 reserved families and the consumed 64-title panel are blogs. They are not a social-media reference distribution and were not read.",
        "narrative": (
            "The execution file holds 7 validation X rows and 9 validation blog rows, and no validation LinkedIn rows. "
            "Those X rows use the same generic prompt as training. They stay unread as references and are not generation targets. "
            "The October assignment file was counted and its text was not loaded. It contains "
            f"{assignments.get('validation|x', 0)} validation X rows, {assignments.get('validation|linkedin', 0)} validation LinkedIn rows, "
            f"{assignments.get('test|x', 0)} test X rows, and {assignments.get('test|linkedin', 0)} test LinkedIn rows. "
            "Those splits stay preserved. There is no separate consumed social panel in this phase. "
            "The 376 reserved families are blogs and are not a social reference distribution."
        ),
    }
    gaps = {
        "narrative": (
            "The active adapter's social supervision is one generic X prompt and one generic LinkedIn prompt. "
            "Neither prompt names the post that was used as the target. Topic-conditioned social generation therefore changes the instruction and is recorded as a deviation. "
            "Blog articles, openings, and continuations already name the article. Dear SaaStr and other question-answer articles share the blog instruction; they differ in length and shape, so they get separate profiles rather than a new instruction. "
            "The desired application asks for a finished post in a requested medium. Openings and continuations are trained tasks, not the default application request. "
            "The YAML format specs impose headings, a single LinkedIn list, and a numbered X thread. Those shapes are not the empirical defaults in the training posts, so they stay an optional tested component rather than the medium contract."
        )
    }
    summary = {
        "tokenizer": {"base": BASE, "revision": REVISION, "special_tokens": False},
        "youtube_transcript_rows_not_in_executed_mixture": youtube_counts,
        "linkedin_author_counts": dict(author_counts),
        "linkedin_format_counts": dict(format_counts),
        "prompts": prompts,
        "profiles": profiles,
        "evaluation": evaluation,
        "gaps": gaps,
        "dataset_paths": {
            "execution": str(EXECUTION),
            "cleaned": str(CLEANED),
            "october_dataset": str(DEFAULT_DATASET),
            "october_assignments": str(DEFAULT_ASSIGNMENTS),
        },
    }
    metrics = EXP / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "medium_characterization.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (metrics / "reference_profiles.json").write_text(json.dumps(reference_profiles), encoding="utf-8")
    profile_doc = {
        "role": "compact descriptive profiles from authentic material",
        "historical_blog_instruction": application_instruction("blog", "{title}"),
        "historical_x_instruction": historical_instruction("x", ""),
        "historical_linkedin_instruction": historical_instruction("linkedin", ""),
        "topic_conditioned_social_deviation": {
            "x": application_instruction("x", "{topic}"),
            "linkedin": application_instruction("linkedin", "{topic}"),
            "status": "experimental_deviation",
            "reason": "Training used one placeholder prompt per social medium.",
        },
        "platform_character_limits_are_not_token_ceilings": {"x": 280, "linkedin": 3000},
        "profiles": profiles,
        "reference_profile_file": "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json",
    }
    # The ternary above is a mistake if X_LINE is undefined. Fix by not using it.
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    contracts = build_contracts(profiles)
    (CAMPAIGN / "MEDIUM_GENERATION_CONTRACTS.json").write_text(json.dumps(contracts, indent=2), encoding="utf-8")
    (CAMPAIGN / "MEDIUM_PROFILES.json").write_text(json.dumps(profile_doc, indent=2), encoding="utf-8")
    text = markdown(summary)
    (CAMPAIGN / "AUTHENTIC_MEDIUM_CHARACTERIZATION.md").write_text(text, encoding="utf-8")
    (EXP / "notes.md").write_text(
        "# Notes\n\nQuestion: what lengths, shapes, and instructions does the authentic training material actually have?\n\n"
        "Held fixed: no generation, no training, no reserved-family reads. Panel group ids were excluded from train reference profiles.\n\n"
        "Failures: none in the census. YouTube remains outside the executed mixture. Social validation text was not loaded.\n",
        encoding="utf-8",
    )
    print(json.dumps({name: {"n": item["n"], "ceiling": item["output_ceiling_candidate_tokens"]} for name, item in profiles.items()}, indent=2))


if __name__ == "__main__":
    main()
