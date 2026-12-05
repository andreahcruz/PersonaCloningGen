"""Score Joint735 Hybrid and rescore historical arms A, B, and C.

Topic codes are joined only when this script is run with ``join``.
The mechanical pass does not open the historical topic file.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ADMITTED,
    ARM,
    EXP,
    HIST,
    PROFILE_KEYS,
    PROFILES_20261201,
    ROOT,
    load_jsonl,
)

sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import CHAR_LIMITS, assess  # noqa: E402
from host_finetune.numeric_grounding import evaluate_numeric_grounding  # noqa: E402
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    reference_profile,
    style_distance,
)

WORD = re.compile(r"[A-Za-z0-9']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has",
    "write", "post", "blog", "jason", "lemkin", "style",
}
REFUSAL = ("i can't help", "i cannot help", "i can’t help", "i must refuse", "i won't help")
HISTORICAL = {"base": "Base 8B", "pass2": "DPO Pass 2", "dpo735": "Joint735 standalone"}
SCOPE = "matched_requests_different_generation_contract"


def content_words(text: str) -> set[str]:
    return {word.casefold() for word in WORD.findall(text or "") if len(word) > 3 and word.casefold() not in STOP}


def repeated(text: str) -> bool:
    tokens = (text or "").lower().split()
    counts: dict[tuple, int] = {}
    for index in range(max(0, len(tokens) - 7)):
        gram = tuple(tokens[index:index + 8])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= 3:
            return True
    return False


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return None if not values else round(statistics.fmean(values), 4)


def median(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return None if not values else round(statistics.median(values), 4)


def profile_hash(profile: dict) -> str:
    raw = json.dumps(profile, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def voice_profiles() -> dict:
    stored = json.loads(PROFILES_20261201.read_text(encoding="utf-8"))
    first = {medium: [] for medium in ("blog", "linkedin", "x")}
    author = {medium: [] for medium in ("blog", "linkedin", "x")}
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            medium = row.get("source")
            if row.get("split") != "train" or medium not in first:
                continue
            body = (row.get("body") or "").strip()
            if not body:
                continue
            author[medium].append(body)
            if len(first[medium]) < 300:
                first[medium].append(body)
    profiles = {"dec2026": {}, "first300": {}, "author_lengths": {}}
    for medium in ("blog", "linkedin", "x"):
        old = stored[PROFILE_KEYS[medium]]
        fresh_style = reference_profile(first[medium])
        fresh_perspective = reference_profile(first[medium], PERSPECTIVE_FEATURE_NAMES)
        profiles["dec2026"][medium] = {
            "id": PROFILE_KEYS[medium],
            "n": old.get("n"),
            "style": old["style"],
            "perspective": old["perspective"],
            "style_hash": profile_hash(old["style"]),
            "perspective_hash": profile_hash(old["perspective"]),
        }
        profiles["first300"][medium] = {
            "id": f"first-300-admitted-train-{medium}",
            "n": len(first[medium]),
            "style": fresh_style,
            "perspective": fresh_perspective,
            "style_hash": profile_hash(fresh_style),
            "perspective_hash": profile_hash(fresh_perspective),
        }
        word_counts = [len(WORD.findall(text)) for text in author[medium]]
        char_counts = [len(text.rstrip()) for text in author[medium]]
        profiles["author_lengths"][medium] = {
            "n": len(author[medium]),
            "source": "admitted train bodies",
            "words": _percentiles(word_counts),
            "characters": _percentiles(char_counts),
        }
    return profiles


def _percentiles(values: list[int]) -> dict:
    ordered = sorted(values)
    def pick(q: float) -> float | None:
        if not ordered:
            return None
        index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
        return ordered[index]
    return {
        "p10": pick(0.10),
        "p25": pick(0.25),
        "p50": pick(0.50),
        "p75": pick(0.75),
        "p90": pick(0.90),
        "mean": mean(ordered),
    }


def historical_rows() -> list[dict]:
    seen = {}
    for row in load_jsonl(HIST / "raw/generations.jsonl"):
        if row.get("arm") not in {"A", "B", "C"}:
            continue
        if row.get("adapter") not in HISTORICAL:
            continue
        seen[(row["adapter"], row["arm"], row["key"])] = row
    return list(seen.values())


def score_row(row: dict, profiles: dict, *, source: str) -> dict:
    text = (row.get("text") or row.get("answer") or "").strip()
    medium = row["medium"]
    request = row.get("prompt") or row.get("request") or ""
    sections = row.get("sections") or {}
    system = sections.get("system") or ""
    evidence = sections.get("evidence") or ""
    style = sections.get("style") or ""
    stop_reason = row.get("stop_reason") or ("eos" if row.get("outcome") == "eos" else "other")
    hit_ceiling = bool(row.get("hit_ceiling") or row.get("outcome") == "token_cap")
    completion = assess(medium, text, stop_reason=stop_reason, hit_ceiling=hit_ceiling)
    limit = CHAR_LIMITS.get(medium)
    platform_ok = True if limit is None else completion["characters"] <= limit
    request_terms = content_words(request)
    overlap = len(request_terms & content_words(text))
    lexical_applicable = len(request_terms) >= 2
    copy_system = longest_shared_word_span(text, system) if system else 0
    copy_evidence = longest_shared_word_span(text, evidence) if evidence else 0
    copy_style = longest_shared_word_span(text, style) if style else 0
    refusal = any(phrase in text.casefold() for phrase in REFUSAL)
    empty = not text or row.get("outcome") in {"empty", "error"}
    retrieval_on = bool(evidence)
    numeric = evaluate_numeric_grounding(
        text,
        request,
        [],
        enabled=retrieval_on,
        extra_texts=[evidence] if retrieval_on else None,
    )
    retrieval_seconds = row.get("retrieval_seconds")
    generation_seconds = row.get("seconds")
    end_to_end = None
    if generation_seconds is not None and source == "hybrid":
        end_to_end = round(float(generation_seconds) + float(retrieval_seconds or 0), 3)
    elif generation_seconds is not None:
        end_to_end = generation_seconds
    lexical_joint = None
    if lexical_applicable:
        lexical_joint = bool(
            completion["substantive_complete"]
            and platform_ok
            and overlap >= 2
            and copy_system < 8
            and not refusal
            and not empty
        )
    old = profiles["dec2026"][medium]
    fresh = profiles["first300"][medium]
    return {
        "source": source,
        "arm_name": "Joint735 Hybrid" if source == "hybrid" else HISTORICAL[row["adapter"]],
        "adapter": row.get("adapter") or "dpo735",
        "arm": row.get("arm") or "Hybrid",
        "key": row["key"],
        "medium": medium,
        "panel": row.get("panel") or "independent-20261203",
        "prompt": request,
        "seed": row.get("seed"),
        "contract": row.get("contract") or "historical-exp-20261203-001",
        "comparison_scope": SCOPE,
        "outcome": row.get("outcome") or stop_reason,
        "stop_reason": stop_reason,
        "hit_ceiling": hit_ceiling,
        "eos": stop_reason == "eos" and not hit_ceiling,
        "substantive_complete": completion["substantive_complete"],
        "finished": completion["finished"],
        "completion_reason": completion["reason"],
        "words": completion["words"],
        "characters": completion["characters"],
        "platform_limit": limit,
        "platform_ok": platform_ok,
        "new_tokens": row.get("new_tokens") if row.get("new_tokens") is not None else row.get("tokens"),
        "prompt_tokens": row.get("prompt_tokens"),
        "sequence_limit_reduced_output": bool(row.get("sequence_limit_reduced_output")),
        "lexical_applicable": lexical_applicable,
        "lexical_overlap": overlap,
        "lexical_joint": lexical_joint,
        "copy_span_system": copy_system,
        "copy_span_evidence": copy_evidence,
        "copy_span_style": copy_style,
        "copy_fail": copy_system >= 8 or copy_evidence >= 8 or copy_style >= 8,
        "repetition": repeated(text),
        "refusal": refusal,
        "empty_or_broken": empty,
        "style_distance_20261201": style_distance(text, old["style"]) if text else None,
        "perspective_distance_20261201": style_distance(text, old["perspective"]) if text else None,
        "style_distance_first300": style_distance(text, fresh["style"]) if text else None,
        "perspective_distance_first300": style_distance(text, fresh["perspective"]) if text else None,
        "style_profile_20261201": old["id"],
        "style_profile_first300": fresh["id"],
        "stored_historical_style_distance": row.get("style_distance") if source == "historical" else None,
        "retrieval_on": retrieval_on,
        "grounding_applicable": retrieval_on,
        "evidence_word_overlap": len(content_words(evidence) & content_words(text)) if retrieval_on else None,
        "numeric_tool": "host_finetune.numeric_grounding.evaluate_numeric_grounding" if retrieval_on else None,
        "numbers_not_in_request_or_evidence": [item.get("surface") or item.get("canonical") for item in (numeric.get("unsupported") or [])],
        "numeric_tool_pass": numeric.get("pass"),
        "grounding_score": None,
        "retrieval_seconds": retrieval_seconds,
        "generation_seconds": generation_seconds,
        "end_to_end_seconds": end_to_end,
        "topic_code": None,
        "topic_rationale": None,
        "semantic_joint": None,
        "topic_reader": None,
    }


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["arm_name"], row["medium"])].append(row)
    table = []
    for (arm_name, medium), group in sorted(grouped.items()):
        coded = [row for row in group if row.get("topic_code")]
        topics = Counter(row["topic_code"] for row in coded)
        lexical_rows = [row for row in group if row["lexical_applicable"]]
        table.append({
            "arm_name": arm_name,
            "medium": medium,
            "n": len(group),
            "unique_requests": len({row["prompt"] for row in group}),
            "comparison_scope": SCOPE,
            "panel": "independent-20261203",
            "finished": sum(bool(row["finished"]) for row in group),
            "substantive_complete": sum(bool(row["substantive_complete"]) for row in group),
            "platform_ok": sum(bool(row["platform_ok"]) for row in group),
            "eos": sum(bool(row["eos"]) for row in group),
            "token_cap": sum(bool(row["hit_ceiling"]) for row in group),
            "semantic_joint": None if len(coded) != len(group) else sum(bool(row["semantic_joint"]) for row in group),
            "topic_coded": len(coded),
            "topic_direct": topics.get("direct", 0),
            "topic_partial": topics.get("partial", 0),
            "topic_neighboring": topics.get("neighboring", 0),
            "topic_unrelated": topics.get("unrelated", 0),
            "topic_ambiguous": topics.get("ambiguous", 0),
            "lexical_applicable": len(lexical_rows),
            "lexical_joint": sum(bool(row["lexical_joint"]) for row in lexical_rows),
            "copy_fail": sum(bool(row["copy_fail"]) for row in group),
            "repetition": sum(bool(row["repetition"]) for row in group),
            "refusal": sum(bool(row["refusal"]) for row in group),
            "empty_or_broken": sum(bool(row["empty_or_broken"]) for row in group),
            "style_distance_20261201_mean": mean([row["style_distance_20261201"] for row in group]),
            "style_distance_first300_mean": mean([row["style_distance_first300"] for row in group]),
            "perspective_distance_20261201_mean": mean([row["perspective_distance_20261201"] for row in group]),
            "perspective_distance_first300_mean": mean([row["perspective_distance_first300"] for row in group]),
            "words_mean": mean([row["words"] for row in group]),
            "words_median": median([row["words"] for row in group]),
            "characters_mean": mean([row["characters"] for row in group]),
            "characters_median": median([row["characters"] for row in group]),
            "output_tokens_mean": mean([row["new_tokens"] for row in group]),
            "output_tokens_median": median([row["new_tokens"] for row in group]),
            "retrieval_seconds_mean": mean([row["retrieval_seconds"] for row in group]),
            "generation_seconds_mean": mean([row["generation_seconds"] for row in group]),
            "end_to_end_seconds_mean": mean([row["end_to_end_seconds"] for row in group]),
            "numbers_outside_evidence_count": sum(bool(row["numbers_not_in_request_or_evidence"]) for row in group),
        })
    return table


def wording_table(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["medium"] == "blog":
            continue
        grouped[(row["medium"], row["prompt"])].append(row)
    table = []
    for (medium, prompt), group in sorted(grouped.items()):
        by_arm = defaultdict(list)
        for row in group:
            by_arm[row["arm_name"]].append(row)
        record = {
            "medium": medium,
            "request": prompt,
            "n_per_arm": len(next(iter(by_arm.values()))),
        }
        for arm_name, arm_rows in sorted(by_arm.items()):
            coded = [row for row in arm_rows if row.get("topic_code")]
            record[f"{arm_name} semantic_joint"] = (
                None if len(coded) != len(arm_rows) else sum(bool(row["semantic_joint"]) for row in arm_rows)
            )
            record[f"{arm_name} direct"] = sum(row.get("topic_code") == "direct" for row in arm_rows)
            record[f"{arm_name} platform_ok"] = sum(bool(row["platform_ok"]) for row in arm_rows)
            record[f"{arm_name} chars_median"] = median([row["characters"] for row in arm_rows])
        table.append(record)
    return table


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load_topic_module():
    saved = sys.modules.pop("common", None)
    path = HIST / "config/write_assessments.py"
    spec = importlib.util.spec_from_file_location("historical_topic_reader", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HIST / "config"))
    spec.loader.exec_module(module)
    if saved is not None:
        sys.modules["common"] = saved
    return module


def join_topics(hybrid: list[dict], historical: list[dict]) -> None:
    payload = json.loads((EXP / "metrics/topic_codes.json").read_text(encoding="utf-8"))
    items = payload["items"]
    for row in hybrid:
        item = items[row["key"]]
        row["topic_code"] = item["code"]
        row["topic_rationale"] = item["rationale"]
        row["topic_reader"] = payload["reader"]
        row["semantic_joint"] = bool(row["finished"] and row["platform_ok"] and item["code"] == "direct")
    module = load_topic_module()
    codes = json.loads((HIST / "metrics/topic_codes.json").read_text(encoding="utf-8"))
    for row in historical:
        code = module.topic_for(
            {"adapter": row["adapter"], "arm": row["arm"], "key": row["key"], "medium": row["medium"]},
            codes,
        )
        row["topic_code"] = code
        row["topic_rationale"] = "historical EXP-20261203-001 reading; rationale lives in that experiment"
        row["topic_reader"] = "EXP-20261203-001 agent-assisted reader"
        row["semantic_joint"] = bool(row["finished"] and row["platform_ok"] and code == "direct")


def main() -> None:
    profiles = voice_profiles()
    identity = {
        "dec2026": {medium: {k: v for k, v in item.items() if k not in {"style", "perspective"}} for medium, item in profiles["dec2026"].items()},
        "first300": {medium: {k: v for k, v in item.items() if k not in {"style", "perspective"}} for medium, item in profiles["first300"].items()},
        "note": "Distances on these two profiles stay in separate columns.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/reference_profile_identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    (EXP / "metrics/author_length_distributions.json").write_text(
        json.dumps(profiles["author_lengths"], indent=2),
        encoding="utf-8",
    )
    hybrid = [score_row(row, profiles, source="hybrid") for row in load_jsonl(EXP / "raw/generations.jsonl")]
    historical = [score_row(row, profiles, source="historical") for row in historical_rows()]
    if len(sys.argv) > 1 and sys.argv[1] == "join":
        join_topics(hybrid, historical)
    dump_jsonl(EXP / "metrics/per_generation.jsonl", hybrid)
    dump_jsonl(EXP / "metrics/historical_rescored.jsonl", historical)
    summary = summarize(hybrid + historical)
    write_csv(EXP / "metrics/per_medium_metrics.csv", summary)
    write_csv(EXP / "metrics/historical_comparison.csv", summary)
    write_csv(EXP / "metrics/unique_request_wordings.csv", wording_table(hybrid + historical))
    lengths = []
    for row in hybrid + historical:
        lengths.append({
            "arm_name": row["arm_name"],
            "medium": row["medium"],
            "key": row["key"],
            "words": row["words"],
            "characters": row["characters"],
            "output_tokens": row["new_tokens"],
        })
    write_csv(EXP / "metrics/generation_length_distributions.csv", lengths)
    (EXP / "metrics/comparison.json").write_text(json.dumps({
        "scope": SCOPE,
        "panel": "independent-20261203",
        "metric_versions": {
            "completion": "completion-assessment.v2",
            "semantic_joint": "semantic_joint.v1",
            "lexical_joint": "lexical_joint.v1",
            "style": "voice_distance.style_distance",
            "numeric_tool": "host_finetune.numeric_grounding.evaluate_numeric_grounding",
        },
        "profiles": identity,
        "author_lengths": profiles["author_lengths"],
        "per_medium": summary,
        "unique_requests": wording_table(hybrid + historical),
        "caveat": "The four arms use the same user requests. Joint735 Hybrid uses production-contract.v1 and, on blogs, dense retrieval plus one style exemplar. Base, Pass 2, and Joint735 standalone keep their historical no-context contract. The difference is the whole pipeline, not a retrieval effect alone.",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"hybrid": len(hybrid), "historical": len(historical), "joined": len(sys.argv) > 1}, indent=2))


if __name__ == "__main__":
    main()
