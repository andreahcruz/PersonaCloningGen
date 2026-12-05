"""Rescore saved X drafts under both joint-success contracts. No generation."""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
IND = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval"
ARCH = ROOT / "experiments/EXP-20261204-004-joint735-inference"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ARCH / "config"))

from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess  # noqa: E402
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402
from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, style_distance  # noqa: E402
from score import profiles as exp004_profiles  # noqa: E402

WORD = re.compile(r"[A-Za-z0-9']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has",
    "write", "post", "blog", "jason", "lemkin", "style",
}
REFUSAL = ("i can't help", "i cannot help", "i can’t help")
HIST_PROFILES = json.loads(
    (ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8")
)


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


def pack(text: str, request: str, medium: str, stop_reason: str, hit_ceiling: bool, style_new, stance_new, style_old) -> dict:
    completion = assess(medium, text, stop_reason=stop_reason, hit_ceiling=hit_ceiling)
    limit = CHAR_LIMITS.get(medium)
    platform = True if limit is None else completion["characters"] <= limit
    hits = len(content_words(request) & content_words(text))
    copy_span = longest_shared_word_span(text, "Medium: x. Do not exceed 280 characters.")
    refusal = any(phrase in (text or "").casefold() for phrase in REFUSAL)
    lexical_joint = bool(
        completion["substantive_complete"]
        and platform
        and hits >= 2
        and copy_span < 8
        and not refusal
        and stop_reason != "error"
    )
    return {
        "eos": stop_reason == "eos" and not hit_ceiling,
        "substantive_complete": bool(completion["substantive_complete"]),
        "historical_finished": bool(completion["finished"]),
        "platform_ok": platform,
        "topic_hits": hits,
        "lexical_topic_pass": hits >= 2,
        "copy_span": copy_span,
        "copy_fail": copy_span >= 8,
        "repetition": repeated(text),
        "refusal": refusal,
        "lexical_joint": lexical_joint,
        "words": completion["words"],
        "characters": completion["characters"],
        "closing_class": completion["closing_class"],
        "completion_reason": completion["reason"],
        "style_exp004": style_distance(text, style_new) if text else None,
        "perspective_exp004": style_distance(text, stance_new) if text else None,
        "style_historical_profile": style_distance(text, style_old) if text else None,
    }


def summarize(rows: list[dict], topic_key: str | None = None) -> dict:
    n = len(rows)
    def count(name):
        return sum(bool(row[name]) for row in rows)

    semantic_joint = None
    direct = None
    if topic_key and rows and rows[0].get(topic_key) is not None:
        direct = sum(row.get(topic_key) == "direct" for row in rows)
        semantic_joint = sum(
            row["historical_finished"] and row["platform_ok"] and row.get(topic_key) == "direct"
            for row in rows
        )
    only_lexical = sum(
        row["historical_finished"] and row["platform_ok"] and not row["copy_fail"] and not row["refusal"] and not row["lexical_topic_pass"]
        for row in rows
    )
    only_length = sum(
        row["historical_finished"] and row["lexical_topic_pass"] and not row["copy_fail"] and not row["refusal"] and not row["platform_ok"]
        for row in rows
    )
    only_completion = sum(
        row["eos"] and row["platform_ok"] and row["lexical_topic_pass"] and not row["copy_fail"] and not row["refusal"] and not row["substantive_complete"]
        for row in rows
    )
    return {
        "n": n,
        "evaluator_completion": EVALUATOR_VERSION,
        "eos": count("eos"),
        "substantive_complete": count("substantive_complete"),
        "historical_finished": count("historical_finished"),
        "platform_ok": count("platform_ok"),
        "lexical_topic_pass": count("lexical_topic_pass"),
        "copy_fail": count("copy_fail"),
        "repetition": count("repetition"),
        "refusal": count("refusal"),
        "lexical_joint_v1": count("lexical_joint"),
        "semantic_direct": direct,
        "semantic_joint_v1": semantic_joint,
        "fail_only_lexical_topic": only_lexical,
        "fail_only_length": only_length,
        "fail_only_semantic_completion": only_completion,
        "characters_mean": round(sum(row["characters"] for row in rows) / n, 1) if n else None,
        "words_mean": round(sum(row["words"] for row in rows) / n, 1) if n else None,
        "style_exp004_mean": _mean(row["style_exp004"] for row in rows),
        "style_historical_profile_mean": _mean(row["style_historical_profile"] for row in rows),
        "perspective_exp004_mean": _mean(row["perspective_exp004"] for row in rows),
    }


def _mean(values) -> float | None:
    nums = [float(value) for value in values if value is not None]
    return None if not nums else round(sum(nums) / len(nums), 4)


def historical_rows(style_new, stance_new, style_old) -> list[dict]:
    topics = {}
    with (IND / "INDEPENDENT_SEMANTIC_ASSESSMENTS.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["adapter"] == "dpo735" and row["architecture_id"] == "C" and row["medium"] == "x":
                topics[row["request_id"]] = row
    saved = []
    with (IND / "raw/generations.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("adapter") != "dpo735" or row.get("arm") != "C" or row.get("medium") != "x":
                continue
            stop = "eos" if row.get("stop_reason") == "eos" else "other"
            scored = pack(row.get("answer") or "", row.get("prompt") or "", "x", stop, bool(row.get("hit_ceiling")), style_new, stance_new, style_old)
            topic = topics.get(row["key"], {})
            scored.update({
                "collection": "historical_joint735_x",
                "id": row["key"],
                "prompt": row.get("prompt"),
                "text": row.get("answer") or "",
                "saved_topic_code": topic.get("topic_code"),
                "saved_joint_success": topic.get("joint_success") == "True",
                "model_hash": row.get("model_hash"),
                "seed": row.get("seed"),
                "prompt_tokens": row.get("prompt_tokens"),
                "new_tokens": row.get("tokens"),
            })
            saved.append(scored)
    return saved


def latest_rows(style_new, stance_new, style_old) -> list[dict]:
    saved = []
    for name in ("round1", "round2", "round3"):
        path = ARCH / "raw" / f"generations_{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("medium") != "x" or row.get("config_id") not in {"C00", "C03"}:
                continue
            if name != "round3" and row.get("config_id") != "C00":
                continue
            if name == "round3" and row.get("config_id") not in {"C00", "C03"}:
                continue
            stop = "eos" if row.get("outcome") == "eos" else ("other" if row.get("outcome") != "token_cap" else "other")
            scored = pack(
                row.get("text") or "",
                row.get("request") or "",
                "x",
                "eos" if row.get("outcome") == "eos" else "other",
                row.get("outcome") == "token_cap",
                style_new,
                stance_new,
                style_old,
            )
            label = {
                ("round1", "C00"): "latest_round1_c00_x",
                ("round2", "C00"): "latest_round2_c00_x",
                ("round3", "C00"): "latest_finalist_c00_x",
                ("round3", "C03"): "latest_finalist_c03_x",
            }[(name, row["config_id"])]
            scored.update({
                "collection": label,
                "id": row["prompt_id"],
                "prompt": row.get("request"),
                "text": row.get("text") or "",
                "saved_topic_code": None,
                "category": row.get("category"),
                "outcome": row.get("outcome"),
                "new_tokens": row.get("new_tokens"),
                "prompt_tokens": row.get("prompt_tokens"),
            })
            saved.append(scored)
    return saved


def main() -> None:
    style_new, stance_new = exp004_profiles()
    style_old = HIST_PROFILES["train_x"]["style"]
    historical = historical_rows(style_new["x"], stance_new["x"], style_old)
    latest = latest_rows(style_new["x"], stance_new["x"], style_old)
    groups = {"historical_joint735_x": historical}
    for row in latest:
        groups.setdefault(row["collection"], []).append(row)
    summary = {name: summarize(rows, "saved_topic_code") for name, rows in groups.items()}
    hash_ok = Counter(row["model_hash"] for row in historical)
    payload = {
        "joint_success_versions": {
            "semantic_joint.v1": "completion-assessment.v2 finished (substantive and EOS) AND platform character limit AND agent-assisted topic code direct. No lexical overlap gate. No copy gate. Used by EXP-20261203-001.",
            "lexical_joint.v1": "completion-assessment.v2 substantive_complete AND platform limit AND at least two request content words AND system-prompt copy span under 8 AND not a refusal. Used by EXP-20261204-004. Content words are alphanumeric tokens longer than 3 characters, excluding a fixed stop list that includes write, post, jason, lemkin, and style.",
        },
        "checkpoint_hashes_in_historical_x": dict(hash_ok),
        "summary": summary,
        "historical_prompt_kind": "taxonomy label",
        "latest_prompt_kind": "opening sentence clipped at 24 words",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/x_discrepancy_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/x_rescore.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in historical + latest),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
