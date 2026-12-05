"""Read-only diagnosis of the frozen October comparison. Does not train or rescore."""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
TOPIC = ROOT / "experiments/EXP-20261116-003-expanded-topic-sft"
PANEL = ROOT / "experiments/EXP-20261114-004-architecture-panel"
MULTI = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    return (text or "").split()


def slice_words(text: str, start: int, count: int) -> str:
    return " ".join(words(text)[start:start + count])


def mean(values: list[float]) -> float | None:
    return None if not values else statistics.fmean(values)


def summarize(pairs: list[dict], key: str) -> dict:
    values = [row[key] for row in pairs if row.get(key) is not None]
    return {"n": len(values), "mean": None if not values else round(statistics.fmean(values), 4)}


def main() -> None:
    from host_finetune.relabel_continuations import sentence_final
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.voice_distance import style_distance, style_features

    topic_gen = {(row["id"], row["medium"]): row for row in read_jsonl(TOPIC / "raw/generations.jsonl") if row.get("arm") == "topic"}
    base_gen = {(row["id"], row["medium"]): row for row in read_jsonl(PANEL / "NEW_GENERATIONS.jsonl") if row.get("arm") == "B"}
    topic_scored = {(row["id"], row["medium"]): row for row in read_jsonl(TOPIC / "metrics/scored_rows.jsonl") if row.get("arm") == "topic"}
    base_scored = {(row["id"], row["medium"]): row for row in read_jsonl(PANEL / "metrics/rows.jsonl") if row.get("arm") == "B"}
    pack = build_reference_pack(load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls())

    pairs = []
    for key, fresh in topic_gen.items():
        old = base_gen.get(key)
        if old is None:
            continue
        fresh_score = topic_scored.get(key, {})
        old_score = base_scored.get(key, {})
        fresh_style = (fresh_score.get("persona_style") or {}).get("distance")
        old_style = (old_score.get("persona_style") or {}).get("distance")
        answer_new = fresh.get("answer") or ""
        answer_old = old.get("answer") or ""
        row = {
            "id": key[0],
            "medium": key[1],
            "topic": fresh.get("topic") or fresh.get("query"),
            "style_new": fresh_style,
            "style_old": old_style,
            "style_delta": None if fresh_style is None or old_style is None else fresh_style - old_style,
            "words_new": len(words(answer_new)),
            "words_old": len(words(answer_old)),
            "final_new": sentence_final(answer_new),
            "final_old": sentence_final(answer_old),
            "stop_new": fresh.get("stop_reason"),
            "stop_old": old.get("stop_reason"),
            "early_new": fresh.get("early_eos"),
            "early_old": old.get("early_eos"),
            "task_new": (fresh_score.get("task_adherence") or {}).get("score"),
            "task_old": (old_score.get("task_adherence") or {}).get("score"),
        }
        pairs.append(row)

    by_medium = {}
    for medium in ("blog", "linkedin", "x", "talk"):
        group = [row for row in pairs if row["medium"] == medium]
        stops = Counter((row["stop_new"], row["final_new"], row["stop_old"], row["final_old"]) for row in group)
        by_medium[medium] = {
            "n": len(group),
            "style_delta": summarize(group, "style_delta"),
            "words_new": summarize(group, "words_new"),
            "words_old": summarize(group, "words_old"),
            "completion_new": mean([1.0 if row["final_new"] else 0.0 for row in group]),
            "completion_old": mean([1.0 if row["final_old"] else 0.0 for row in group]),
            "stop_new": dict(Counter(row["stop_new"] for row in group)),
            "stop_old": dict(Counter(row["stop_old"] for row in group)),
            "final_by_stop_new": {
                reason: {
                    "n": sum(row["stop_new"] == reason for row in group),
                    "final": sum(row["stop_new"] == reason and row["final_new"] for row in group),
                }
                for reason in ("eos", "length")
            },
            "final_by_stop_old": {
                reason: {
                    "n": sum(row["stop_old"] == reason for row in group),
                    "final": sum(row["stop_old"] == reason and row["final_old"] for row in group),
                }
                for reason in ("eos", "length")
            },
            "gain_cells": sum(row["final_new"] and not row["final_old"] for row in group),
            "loss_cells": sum(row["final_old"] and not row["final_new"] for row in group),
        }
        del stops

    length_bins = []
    for medium in ("blog", "linkedin", "x"):
        for lo, hi, label in ((0, 80, "0-79"), (80, 180, "80-179"), (180, 400, "180-399"), (400, 10000, "400+")):
            group = [row for row in pairs if row["medium"] == medium and lo <= row["words_new"] < hi]
            length_bins.append({
                "medium": medium,
                "words_new": label,
                "n": len(group),
                "style_delta": summarize(group, "style_delta")["mean"],
                "completion_new": mean([1.0 if row["final_new"] else 0.0 for row in group]),
            })

    profiles = {}
    slice_rows = []
    for medium in ("blog", "linkedin"):
        profile = ((pack.get("media") or {}).get(medium) or {}).get("style_profile") or {}
        profiles[medium] = bool(profile)
        for key_name, start in (("first_100", 0), ("middle_100", 100), ("last_100", -100)):
            deltas = []
            for row in pairs:
                if row["medium"] != medium:
                    continue
                fresh = topic_gen[(row["id"], medium)]["answer"]
                old = base_gen[(row["id"], medium)]["answer"]
                if len(words(fresh)) < 200 or len(words(old)) < 200:
                    continue
                if start < 0:
                    fresh_slice = " ".join(words(fresh)[-100:])
                    old_slice = " ".join(words(old)[-100:])
                else:
                    fresh_slice = slice_words(fresh, start, 100)
                    old_slice = slice_words(old, start, 100)
                new_d = style_distance(fresh_slice, profile)
                old_d = style_distance(old_slice, profile)
                if new_d is None or old_d is None:
                    continue
                deltas.append(new_d - old_d)
            slice_rows.append({"medium": medium, "slice": key_name, "n": len(deltas), "mean_delta": mean(deltas)})

    feature_shift = {}
    for medium in ("blog", "linkedin", "x"):
        names = ("words_per_sentence", "questions_per_100w", "exclamations_per_100w", "contractions_per_100w", "numbers_per_100w", "first_person_per_100w", "second_person_per_100w", "advice_cues_per_100w", "saas_terms_per_100w", "tradeoff_cues_per_100w", "type_token_ratio")
        acc = {name: [] for name in names}
        for row in pairs:
            if row["medium"] != medium:
                continue
            new_f = style_features(topic_gen[(row["id"], medium)]["answer"])
            old_f = style_features(base_gen[(row["id"], medium)]["answer"])
            for name in names:
                acc[name].append(new_f[name] - old_f[name])
        feature_shift[medium] = {name: round(statistics.fmean(values), 4) for name, values in acc.items() if values}

    linkedin = sorted((row for row in pairs if row["medium"] == "linkedin" and row["style_delta"] is not None), key=lambda row: -row["style_delta"])
    excerpts = []
    for row in linkedin[:8] + linkedin[-3:]:
        fresh = topic_gen[(row["id"], "linkedin")]["answer"]
        old = base_gen[(row["id"], "linkedin")]["answer"]
        excerpts.append({
            **row,
            "new_opening": " ".join(words(fresh)[:40]),
            "old_opening": " ".join(words(old)[:40]),
            "new_ending": " ".join(words(fresh)[-30:]),
            "old_ending": " ".join(words(old)[-30:]),
            "new_text": fresh[:900],
            "old_text": old[:900],
        })

    def corpus_lengths(path: Path, source_key: str, text_key: str) -> dict:
        buckets = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                source = item.get(source_key) or "unknown"
                text = item.get(text_key) or ""
                buckets.setdefault(source, []).append(len(words(text)))
        out = {}
        for source, values in buckets.items():
            ordered = sorted(values)
            out[source] = {
                "n": len(values),
                "median_words": ordered[len(ordered) // 2],
                "p90_words": ordered[min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))],
            }
        return out

    exposure = {"multitask_rows": 0, "multitask_sources": Counter(), "multitask_tasks": Counter(), "instructions": Counter()}
    with MULTI.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            exposure["multitask_rows"] += 1
            exposure["multitask_sources"][item.get("source") or item.get("medium") or "unknown"] += 1
            exposure["multitask_tasks"][item.get("task") or item.get("task_type") or "unknown"] += 1
            instruction = item.get("instruction") or ""
            exposure["instructions"]["has_instruction" if instruction else "no_instruction"] += 1
    exposure["multitask_sources"] = dict(exposure["multitask_sources"])
    exposure["multitask_tasks"] = dict(exposure["multitask_tasks"])
    exposure["instructions"] = dict(exposure["instructions"])
    sample = json.loads(MULTI.open(encoding="utf-8").readline())
    exposure["multitask_keys"] = sorted(sample.keys())

    topic_rows = read_jsonl(TOPIC / "config/train_rows.jsonl")
    instruction_prefixes = Counter(row["instruction"].split(":", 1)[0] for row in topic_rows)
    report = {
        "pairs": len(pairs),
        "by_medium": by_medium,
        "length_bins": length_bins,
        "slice_style_same_function": slice_rows,
        "feature_mean_delta_topic_minus_250": feature_shift,
        "linkedin_excerpts": excerpts,
        "authentic_topic_sft_words": corpus_lengths(TOPIC / "config/train_rows.jsonl", "source", "output"),
        "topic_instruction_prefixes": dict(instruction_prefixes),
        "multitask_exposure": exposure,
        "completion_definition": "sentence-final non-empty answer; early EOS does not fail a finished answer",
    }
    out = EXP / "metrics/diagnosis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pairs": report["pairs"], "by_medium_completion": {k: {"new": v["completion_new"], "old": v["completion_old"], "gain": v["gain_cells"], "loss": v["loss_cells"]} for k, v in by_medium.items()}}, indent=2))


if __name__ == "__main__":
    main()
