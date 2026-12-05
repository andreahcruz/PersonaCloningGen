"""Score Joint735 generations with the existing mechanical metrics.

Joint success stays the historical usability gate. Style, perspective,
copy source, and numerical overlap are reported beside it. No composite
score is created.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXP, ROOT, load_jsonl  # noqa: E402

sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import assess  # noqa: E402
from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS  # noqa: E402
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402
from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, reference_profile, style_distance  # noqa: E402

WORD = re.compile(r"[A-Za-z0-9']+")
NUMBER = re.compile(r"\$\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|k))?|\b\d+(?:\.\d+)?%", re.I)
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has",
    "write", "post", "blog", "jason", "lemkin", "style",
}
REFUSAL = ("i can't help", "i cannot help", "i can’t help")


def words(text: str) -> set[str]:
    return {word.casefold() for word in WORD.findall(text or "") if len(word) > 3 and word.casefold() not in STOP}


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return None if not values else statistics.fmean(values)


def repeated(text: str) -> bool:
    tokens = (text or "").lower().split()
    counts: dict[tuple, int] = {}
    for index in range(max(0, len(tokens) - 7)):
        gram = tuple(tokens[index:index + 8])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= 3:
            return True
    return False


def profiles() -> tuple[dict, dict]:
    admitted = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
    texts = {medium: [] for medium in ("blog", "linkedin", "x")}
    with admitted.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            medium = row.get("source")
            if row.get("split") == "train" and medium in texts and len(texts[medium]) < 300:
                body = (row.get("body") or "").strip()
                if body:
                    texts[medium].append(body)
    style = {medium: reference_profile(rows) for medium, rows in texts.items()}
    stance = {medium: reference_profile(rows, PERSPECTIVE_FEATURE_NAMES) for medium, rows in texts.items()}
    return style, stance


def numbers(text: str) -> set[str]:
    return {match.group(0).casefold() for match in NUMBER.finditer(text or "")}


def section_map(row: dict) -> dict:
    if row.get("sections"):
        return row["sections"]
    rendered_path = EXP / "raw/rendered" / f"{row['config_id']}.json"
    if row["config_id"] == "H00" or not rendered_path.is_file():
        return {"system": "", "profile": "", "style": "", "evidence": "", "format": "", "user": row.get("request") or ""}
    rendered = json.loads(rendered_path.read_text(encoding="utf-8"))
    match = next(item for item in rendered if item["id"] == row["prompt_id"])
    return match.get("sections") or {}


def score_file(path: Path) -> list[dict]:
    style, stance = profiles()
    scored = []
    for row in load_jsonl(path):
        text = row.get("text") or ""
        sections = section_map(row)
        incomplete = row.get("outcome") in {"token_cap", "empty", "error"}
        completion = assess(
            row["medium"],
            text,
            stop_reason="eos" if row.get("outcome") == "eos" else "other",
            hit_ceiling=row.get("outcome") == "token_cap",
        )
        limit = PLATFORM_CHAR_LIMITS.get(row["medium"])
        platform_ok = True if limit is None else completion["characters"] <= limit
        topic_hits = len(words(row.get("request") or sections.get("user") or "") & words(text))
        spans = {name: longest_shared_word_span(text, body) for name, body in sections.items() if body}
        copy_span = spans.get("system", 0)
        longest_name = max(spans, key=spans.get) if spans else None
        evidence_nums = numbers(sections.get("evidence") or "")
        request_nums = numbers(row.get("request") or "")
        output_nums = numbers(text)
        opening = " ".join(text.split()[:8])
        continued = bool(opening) and (
            longest_shared_word_span(opening, sections.get("evidence") or "") >= 8
            or longest_shared_word_span(opening, sections.get("style") or "") >= 8
        )
        refusal = any(phrase in text.casefold() for phrase in REFUSAL)
        joint = bool(
            completion["substantive_complete"]
            and platform_ok
            and topic_hits >= 2
            and copy_span < 8
            and not refusal
            and row.get("outcome") not in {"empty", "error"}
        )
        scored.append({
            "config_id": row["config_id"],
            "prompt_id": row["prompt_id"],
            "medium": row["medium"],
            "panel": row.get("panel") or row.get("stage"),
            "category": row.get("category"),
            "outcome": row.get("outcome"),
            "finished": bool(completion["substantive_complete"]),
            "platform_ok": platform_ok,
            "topic_hits": topic_hits,
            "copy_span": copy_span,
            "copy_fail": copy_span >= 8,
            "copy_section_spans": spans,
            "longest_copy_section": longest_name if spans and spans[longest_name] >= 8 else None,
            "copy_is_evidence_or_style": max(spans.get("evidence", 0), spans.get("style", 0)) >= 8,
            "refusal": refusal,
            "repetition": repeated(text),
            "excerpt_continuation": continued,
            "evidence_numbers": sorted(evidence_nums),
            "evidence_numbers_used": sorted(evidence_nums & output_nums),
            "unsupported_numbers": sorted(output_nums - evidence_nums - request_nums),
            "style_distance": style_distance(text, style[row["medium"]]) if text else None,
            "perspective_distance": style_distance(text, stance[row["medium"]]) if text else None,
            "joint_success": joint,
            "new_tokens": row.get("new_tokens"),
            "prompt_tokens": row.get("prompt_tokens"),
            "seconds": row.get("seconds"),
            "tokens_per_second": row.get("tokens_per_second"),
            "peak_gpu_mib": row.get("peak_gpu_mib"),
            "words": completion["words"],
            "characters": completion["characters"],
            "closing_class": completion["closing_class"],
            "completion_reason": completion["reason"],
        })
    return scored


def summarize(scored: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in scored:
        grouped[(row["config_id"], row["medium"], row["panel"])].append(row)
    table = []
    for (config_id, medium, panel), rows in sorted(grouped.items()):
        table.append({
            "config_id": config_id,
            "medium": medium,
            "panel": panel,
            "n": len(rows),
            "finished": sum(row["finished"] for row in rows),
            "platform_ok": sum(row["platform_ok"] for row in rows),
            "joint_success": sum(row["joint_success"] for row in rows),
            "copy_fail": sum(row["copy_fail"] for row in rows),
            "copy_from_context": sum(row["copy_is_evidence_or_style"] for row in rows),
            "repetition": sum(row["repetition"] for row in rows),
            "excerpt_continuation": sum(row["excerpt_continuation"] for row in rows),
            "token_cap": sum(row["outcome"] == "token_cap" for row in rows),
            "eos": sum(row["outcome"] == "eos" for row in rows),
            "empty": sum(row["outcome"] == "empty" for row in rows),
            "style_distance": mean([row["style_distance"] for row in rows]),
            "perspective_distance": mean([row["perspective_distance"] for row in rows]),
            "seconds_mean": mean([row["seconds"] for row in rows]),
            "new_tokens_mean": mean([row["new_tokens"] for row in rows]),
            "prompt_tokens_mean": mean([row["prompt_tokens"] for row in rows]),
            "tokens_per_second_mean": mean([row["tokens_per_second"] for row in rows]),
            "peak_gpu_mib_max": max((row["peak_gpu_mib"] or 0) for row in rows),
            "unsupported_number_posts": sum(bool(row["unsupported_numbers"]) for row in rows),
            "characters_mean": mean([row["characters"] for row in rows]),
        })
    return table


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "round1"
    source = EXP / "raw" / f"generations_{name}.jsonl"
    scored = score_file(source)
    table = summarize(scored)
    (EXP / "raw" / f"scored_{name}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in scored),
        encoding="utf-8",
    )
    (EXP / "metrics" / f"{name}_table.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(json.dumps({"scored": len(scored), "rows": len(table)}, indent=2))


if __name__ == "__main__":
    main()
