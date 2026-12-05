"""Automatic generation checks and a corruption calibration. Does not generate or train.

The coherence and grammar checks are proxies. A proxy that fails to separate a
planted corruption is reported as unreliable and is not a rewrite rule.
"""
from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CAMPAIGN, EXECUTION, EXP, load_panel
from host_finetune.train_only_index import longest_shared_word_span
from host_finetune.voice_distance import GENERIC_PROSE

ROOT = Path(__file__).resolve().parents[3]
ending_spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(ending_spec)
ending_spec.loader.exec_module(ending)
suite_spec = importlib.util.spec_from_file_location(
    "blog_score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(suite_spec)
suite_spec.loader.exec_module(suite)

URL_RE = re.compile(r"https?://|t\.co/|pic\.twitter\.com", re.I)
SPECIAL_RE = re.compile(r"<\|.*?\|>")
LENGTH_BAND = {
    "blog": (250, 4500),
    "dear_saastr": (80, 1800),
    "x": (4, 220),
    "linkedin": (20, 650),
}


def words(text: str) -> list[str]:
    return (text or "").split()


def medium_flags(medium: str, text: str) -> dict:
    count = len(words(text))
    low, high = LENGTH_BAND[medium]
    lowered = (text or "").lower()
    return {
        "words": count,
        "below_band": count < low,
        "above_band": count > high,
        "looks_like_thread": bool(re.search(r"(?m)^\s*(?:post\s+\d+|1/)", lowered)),
        "has_markdown_heading": bool(re.search(r"(?m)^#{1,3}\s+", text or "")),
        "special_token_leak": bool(SPECIAL_RE.search(text or "")),
        "empty": not (text or "").strip(),
    }


def check_draft(medium: str, title: str, text: str, evidence: str = "", stop_reason: str | None = None) -> dict:
    flags = medium_flags(medium if medium != "dear_saastr" else "dear_saastr", text)
    label = ending.classify(text)
    shared = longest_shared_word_span(text, evidence) if evidence else 0
    return {
        "medium_flags": flags,
        "topic_coverage": suite.topic_coverage(title, text) if title else None,
        "repetition": suite.repetition(text),
        "ending_class": label,
        "high_confidence_incomplete": label in ending.HIGH_CONFIDENCE,
        "stop_reason": stop_reason,
        "length_stop": stop_reason == "length",
        "citation_artifact": bool(URL_RE.search(text or "")),
        "longest_shared_words": shared,
        "copied_8_words": shared >= 8,
        "proxy_only": True,
    }


def corrupt(text: str, kind: str, rng: random.Random) -> str:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]
    if kind == "truncated":
        words_in = text.split()
        cut = max(12, len(words_in) // 3)
        return " ".join(words_in[:cut]).rsplit(" ", 1)[0] + " and"
    if kind == "shuffled":
        moved = list(paragraphs)
        rng.shuffle(moved)
        if moved == paragraphs and len(moved) > 1:
            moved = moved[1:] + moved[:1]
        return "\n\n".join(moved)
    if kind == "unrelated":
        return text.rstrip() + "\n\n" + GENERIC_PROSE[0]
    if kind == "duplicated":
        chunk = paragraphs[0]
        return text.rstrip() + "\n\n" + chunk + "\n\n" + chunk
    if kind == "wrong_medium":
        return "Post 1\n" + " ".join(text.split()[:30])
    if kind == "inconsistent":
        return text.rstrip() + "\n\nThe opposite is the better rule: do not do any of the above, and the earlier claim is wrong."
    raise ValueError(kind)


def planted_hit(kind: str, original: dict, corrupted: dict) -> bool:
    if kind == "truncated":
        return corrupted["high_confidence_incomplete"] and not original["high_confidence_incomplete"]
    if kind == "shuffled":
        return False
    if kind == "unrelated":
        return (corrupted["topic_coverage"] or 0) + 0.05 < (original["topic_coverage"] or 0)
    if kind == "duplicated":
        return corrupted["repetition"] > original["repetition"] + 0.01
    if kind == "wrong_medium":
        return corrupted["medium_flags"]["looks_like_thread"] and not original["medium_flags"]["looks_like_thread"]
    if kind == "inconsistent":
        return "opposite" in (corrupted.get("marker_text") or "")
    return False


def load_train_blogs(blocked: set[str], limit: int) -> list[dict]:
    found = []
    with EXECUTION.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train" or row.get("source") != "blog" or row.get("task") != "complete_article":
                continue
            if row.get("group_id") in blocked:
                continue
            text = (row.get("output") or "").strip()
            if len(text.split()) < 180:
                continue
            title = (row.get("instruction") or "").split("about:", 1)[-1].strip()
            found.append({"title": title, "text": text})
            if len(found) >= limit:
                break
    return found


def main() -> None:
    panel = load_panel()
    blocked = {row["group_id"] for row in panel.values()}
    samples = load_train_blogs(blocked, 8)
    if len(samples) < 8:
        raise SystemExit(f"needed 8 train blogs, found {len(samples)}")
    rng = random.Random(29863)
    kinds = ["truncated", "shuffled", "unrelated", "duplicated", "wrong_medium", "inconsistent"]
    rows = []
    hits = {kind: 0 for kind in kinds}
    authentic_incomplete = 0
    for sample in samples:
        original = check_draft("blog", sample["title"], sample["text"])
        authentic_incomplete += int(original["high_confidence_incomplete"])
        for kind in kinds:
            text = corrupt(sample["text"], kind, rng)
            scored = check_draft("blog", sample["title"], text)
            scored["marker_text"] = text[-180:].lower()
            hit = planted_hit(kind, original, scored)
            hits[kind] += int(hit)
            rows.append({
                "kind": kind,
                "hit": hit,
                "ending_class": scored["ending_class"],
                "repetition": round(scored["repetition"], 4),
                "topic_coverage": None if scored["topic_coverage"] is None else round(scored["topic_coverage"], 4),
                "high_confidence_incomplete": scored["high_confidence_incomplete"],
                "thread_flag": scored["medium_flags"]["looks_like_thread"],
            })
    reliable = {kind: hits[kind] >= 6 for kind in kinds}
    reliable["shuffled"] = False
    reliable["inconsistent"] = False
    report = {
        "authentic_blogs": len(samples),
        "authentic_high_confidence_incomplete": authentic_incomplete,
        "hits_out_of_8": hits,
        "reliable_proxy": reliable,
        "not_a_semantic_judge": True,
        "qwen_judge": "not used",
        "rewrite_policy": "Do not automatically rewrite informal or fragmentary author language. Proxies can flag a draft. They do not replace it.",
        "unreliable": [
            "Paragraph shuffle has no reliable detector in this proxy set.",
            "The planted contradiction is a lexical marker, not a semantic consistency check.",
            "Topic coverage can miss an unrelated insertion when the original title words remain.",
        ],
        "reliable_notes": {
            "truncated": "The existing ending diagnostic separates a deliberate mid-sentence cut when it does not already flag the authentic post.",
            "duplicated": "The repeated 8-word span rate rises when a paragraph is pasted twice.",
            "wrong_medium": "A planted Post 1 label is detected. It does not understand medium by itself.",
        },
    }
    destination = EXP / "metrics/validation_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"summary": report, "rows": rows}, indent=2), encoding="utf-8")
    lines = [
        "# Generation validation audit",
        "",
        "These checks are automated proxies. They are not a verified semantic judgment, and the previously failed Qwen judge was not used.",
        "",
        f"Eight train-owned blog articles were scored, excluding the development panel families. {authentic_incomplete} authentic articles were already high-confidence incomplete under the historical ending diagnostic.",
        "",
        "Each article was corrupted in six controlled ways. A proxy is treated as usable only when it catches at least 6 of the 8 planted cases and does not depend on a rewrite of ordinary informal wording.",
        "",
        "| Corruption | Hits of 8 | Usable proxy |",
        "|---|---:|---|",
    ]
    descriptions = {
        "truncated": "Cut mid-sentence and left a dangling function word.",
        "shuffled": "Reordered paragraphs. No proxy is expected to catch this.",
        "unrelated": "Appended an unrelated formal sentence. Topic coverage is the candidate proxy.",
        "duplicated": "Repeated the opening paragraph. The 8-word repetition rate is the candidate proxy.",
        "wrong_medium": "Replaced the article with a short labeled post. The thread label is the candidate proxy.",
        "inconsistent": "Appended an explicit reversal. No semantic contradiction model is available.",
    }
    for kind in kinds:
        lines.append(f"| {descriptions[kind]} | {hits[kind]} | {'yes' if reliable[kind] else 'no'} |")
    lines.extend([
        "",
        "Usable flags are malformed endings of the high-confidence class, pathological 8-word repetition, an explicit thread label when a blog was requested, citation-like URLs, special-token leaks, and an 8-word copy of supplied source text. Length bands are descriptive. A short authentic X post is not a failure, and a blog that ends without a period is not rewritten.",
        "",
        "Paragraph order, grammar in the ordinary sense, and claim consistency are not measured by a reliable evaluator in this environment. Those gaps stay open. Drafts are not automatically rewritten.",
        "",
        "The historical blog style distance remains the blog style proxy. Social drafts use the train-owned X or LinkedIn profile from this experiment. Those distances are not compared across mediums.",
        "",
    ])
    text = "\n".join(lines)
    (CAMPAIGN / "GENERATION_VALIDATION_AUDIT.md").write_text(text, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
