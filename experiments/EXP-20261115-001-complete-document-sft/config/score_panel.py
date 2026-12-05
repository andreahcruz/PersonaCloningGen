"""Score the frozen Design A panel and apply the pre-registered selection rule.

Checkpoint 250 rows are the already scored arm B rows from EXP-20261114-004.
They are not regenerated or rejudged.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
PANEL = ROOT / "experiments/EXP-20261114-004-architecture-panel"
SPECS = ROOT / "formats/format_specs.yaml"
JOURNAL = EXP / "raw/frozen_generations.jsonl"
SCORED = EXP / "metrics/frozen_rows.jsonl"
PRIOR = PANEL / "metrics/rows.jsonl"
PRIOR_GENERATIONS = PANEL / "NEW_GENERATIONS.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def score() -> dict:
    from host_finetune.claim_judge import (
        EvidenceIndex, claim_prompt, evidence_documents, evidence_report, parse_claims, rag_grounding_report, stance_report,
    )
    from host_finetune.eval_gold_rag import load_format_specs
    from host_finetune.judge_client import DEFAULT_JUDGE_MODEL, judge_family
    from host_finetune.rescore_evidence import (
        calibration_samples, judge_json, load_cache, passages_for, stance_control, writing_record,
    )
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import (
        DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl,
    )
    from host_finetune.unified_eval import CopyIndex, apply_judge_overlay, build_reference_pack, evaluate_row
    from host_finetune.voice_distance import iter_train_texts
    from host_finetune.writing_quality import writing_prompt, writing_quality_gate, writing_quality_unavailable

    traces = read_jsonl(JOURNAL)
    finished = {(row.get("id"), row.get("medium")): row for row in (read_jsonl(SCORED) if SCORED.is_file() else [])}
    dataset = load_jsonl(DEFAULT_DATASET)
    assignments = load_jsonl(DEFAULT_ASSIGNMENTS)
    dispositions = load_jsonl(DEFAULT_GOLD_DISPOSITIONS)
    documents = evidence_documents(dataset, assignments, dispositions)
    index = EvidenceIndex(documents)
    model = DEFAULT_JUDGE_MODEL
    base_url = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
    cache_path = EXP / "raw/judge_cache.jsonl"
    cache = load_cache(cache_path)
    samples = calibration_samples(documents, model, base_url, cache, cache_path)
    writing_gate = writing_quality_gate(samples)
    stance_gate = stance_control(index, model, base_url, cache, cache_path)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/writing_calibration.json").write_text(json.dumps(writing_gate, indent=2) + "\n", encoding="utf-8")
    pack = build_reference_pack(dataset, assignments, dispositions, base_controls())
    pack["writing_quality_calibration"] = {"calibrated": writing_gate["calibrated"], "role": writing_gate["role"]}
    copy_index = CopyIndex(iter_train_texts(dataset, assignments))
    specs = load_format_specs(SPECS)
    print("writing", writing_gate.get("role"), writing_gate.get("reason"), flush=True)
    for trace in traces:
        key = (trace.get("id"), trace.get("medium"))
        if key in finished:
            continue
        if "query" not in trace:
            trace = {**trace, "query": trace.get("topic", "")}
        base = evaluate_row(trace, pack, copy_index, specs)
        draft = (trace.get("answer") or "")[:1800]
        if writing_gate.get("calibrated"):
            parsed = judge_json(writing_prompt(draft, trace.get("topic") or "", trace.get("medium") or ""), model, base_url, 220, cache, cache_path, "writing")
            writing = writing_record(parsed, writing_gate["role"], True, model)
        else:
            writing = writing_quality_unavailable("writing_judge_failed_sanity_check")
            writing["role"] = "diagnostic_only"
            writing["calibrated"] = False
        retrieved = passages_for(trace)
        hits = index.search(f"{trace.get('topic') or ''}\n{draft[:900]}", trace.get("medium") or "", k=4)
        evidence_text = [hit["text"][:650] for hit in hits]
        claims = parse_claims(judge_json(claim_prompt(draft, trace.get("topic") or "", retrieved, evidence_text), model, base_url, 520, cache, cache_path, "claims"), retrieved is not None)
        row = apply_judge_overlay(
            base, writing, rag_grounding_report(claims, retrieved is not None),
            evidence_report(claims, len(evidence_text)), stance_report(claims),
            writing_role=writing_gate["role"], writing_calibrated=bool(writing_gate["calibrated"]),
            stance_role=stance_gate["role"],
        )
        row["arm"] = "design_a"
        row["id"] = trace.get("id")
        row["medium"] = trace.get("medium")
        row["answer"] = trace.get("answer")
        append(SCORED, row)
        finished[key] = row
        print(f"scored {len(finished)} {key}", flush=True)
    return {"writing_calibrated": bool(writing_gate.get("calibrated")), "writing_reason": writing_gate.get("reason"), "judge_model": model, "judge_family": judge_family(model)}


def metric_value(row: dict, metric: str):
    if metric == "style_distance":
        return (row.get("persona_style") or {}).get("distance")
    if metric == "perspective_distance":
        return (row.get("perspective_fidelity") or {}).get("distance")
    if metric == "task_adherence":
        return (row.get("task_adherence") or {}).get("score")
    if metric == "writing_quality":
        writing = row.get("writing_quality") or {}
        if not writing.get("available") or not writing.get("calibrated"):
            return None
        return writing.get("mean")
    if metric == "completion":
        return 1.0 if (row.get("gates") or {}).get("completion", {}).get("pass") else 0.0
    if metric == "format_pass":
        return 1.0 if (row.get("gates") or {}).get("format", {}).get("pass") else 0.0
    if metric == "copy_pass":
        return 1.0 if (row.get("gates") or {}).get("copying_memorization", {}).get("pass") else 0.0
    return None


def paired(old: dict, new: dict, metric: str, medium: str | None = None) -> dict:
    from eval_tools.bootstrap_ci import summarize_paired

    diffs, clusters = [], []
    for key, fresh in new.items():
        prior = old.get(key)
        if prior is None or (medium is not None and key[1] != medium):
            continue
        a, b = metric_value(prior, metric), metric_value(fresh, metric)
        if a is None or b is None:
            continue
        diffs.append(b - a)
        clusters.append(key[0])
    return summarize_paired(diffs, clusters, n_boot=2000, seed=42)


def excludes_below(item: dict) -> bool:
    return item.get("ci_high") is not None and item["ci_high"] < 0


def excludes_above(item: dict) -> bool:
    return item.get("ci_low") is not None and item["ci_low"] > 0


def fixed_length(pack_rows: dict[tuple, dict]) -> dict:
    from eval_tools.voice_fixed import fixed_length_distance
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl

    pack = build_reference_pack(load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls())
    out = {}
    for key, row in pack_rows.items():
        medium = key[1]
        profile = ((pack.get("media") or {}).get(medium) or {}).get("style_profile") or {}
        if medium not in {"blog", "linkedin"} or not profile or not row.get("answer"):
            continue
        from host_finetune.voice_distance import style_distance
        distance, status = fixed_length_distance(row["answer"], 100, lambda text: style_distance(text, profile))
        out[key] = {"style_distance_fixed": distance, "status": status}
    return out


def calibration_pairs() -> dict:
    from host_finetune.relabel_continuations import sentence_final
    from eval_tools.bootstrap_ci import summarize_paired

    bands = {"blog": (325, 865), "linkedin": (69, 219), "x": (17, 34)}
    rows = read_jsonl(EXP / "raw/calibration_generations.jsonl")
    by = {}
    for row in rows:
        answer = row.get("answer") or ""
        by[(row["arm"], row["id"], row["medium"])] = {
            "completion": 1.0 if answer.strip() and sentence_final(answer) else 0.0,
            "stop_reason": row.get("stop_reason"),
            "words": row.get("word_count"),
            "tokens": row.get("generated_tokens_including_stop"),
        }
    diffs, clusters = [], []
    summary = {}
    for medium in ("blog", "linkedin", "x"):
        cells = [row for row in rows if row["medium"] == medium]
        for arm in ("design_a", "checkpoint_250"):
            group = [row for row in cells if row["arm"] == arm]
            words = [row.get("word_count") or 0 for row in group]
            low, high = bands[medium]
            summary[f"{arm}_{medium}"] = {
                "n": len(group),
                "eos": sum(row.get("stop_reason") == "eos" for row in group),
                "cap": sum(row.get("stop_reason") == "length" for row in group),
                "sentence_final": sum(bool((row.get("answer") or "").strip() and sentence_final(row.get("answer") or "")) for row in group),
                "median_words": sorted(words)[len(words) // 2] if words else None,
                "inside_authentic_iqr": sum(low <= count <= high for count in words),
            }
        for row in cells:
            if row["arm"] != "design_a":
                continue
            other = by.get(("checkpoint_250", row["id"], medium))
            fresh = by[(row["arm"], row["id"], medium)]
            if other is None:
                continue
            diffs.append(fresh["completion"] - other["completion"])
            clusters.append(row["id"])
    summary["paired_completion"] = summarize_paired(diffs, clusters, n_boot=2000, seed=42)
    return summary


def decide(comparisons: dict, writing_calibrated: bool, copy_failures: int, calibration: dict) -> dict:
    style = comparisons["style_distance"]["pooled"]
    perspective = comparisons["perspective_distance"]["pooled"]
    task = comparisons["task_adherence"]["pooled"]
    writing = comparisons["writing_quality"]["pooled"]
    writing_blog = comparisons["writing_quality"]["blog"]
    formatting = comparisons["format_pass"]["pooled"]
    reasons = []
    if not (style.get("mean_diff") is not None and style["mean_diff"] < 0 and excludes_below(style)):
        reasons.append("style interval does not exclude zero in the closer direction")
    if excludes_above(perspective):
        reasons.append("perspective interval lies entirely farther from the author")
    if excludes_below(task):
        reasons.append("task adherence interval lies entirely lower")
    if writing_calibrated and (excludes_below(writing) or excludes_below(writing_blog)):
        reasons.append("calibrated writing interval lies entirely lower")
    if excludes_below(formatting):
        reasons.append("format pass interval lies entirely lower")
    if copy_failures:
        reasons.append("copy gate failed")
    production = calibration["paired_completion"]
    if production.get("ci_high") is not None and production["ci_high"] < 0:
        reasons.append("production-ceiling completion interval lies entirely lower")
    return {
        "selected": "checkpoint-164" if not reasons else "checkpoint-250",
        "reasons": reasons or ["style interval excludes zero in the closer direction and no pre-registered guardrail failed"],
        "writing_used_as_gate": writing_calibrated,
        "interval_containing_zero_is_not_equivalence": True,
    }


def main() -> None:
    if SCORED.is_file() and len(read_jsonl(SCORED)) >= 120 and (EXP / "metrics/writing_calibration.json").is_file():
        saved = json.loads((EXP / "metrics/writing_calibration.json").read_text(encoding="utf-8"))
        gate = {"writing_calibrated": bool(saved.get("calibrated")), "writing_reason": saved.get("reason"), "judge_model": "qwen2.5:14b"}
    else:
        gate = score()
    fresh = {(row["id"], row["medium"]): row for row in read_jsonl(SCORED)}
    prior = {(row["id"], row["medium"]): row for row in read_jsonl(PRIOR) if row.get("arm") == "B"}
    metrics = ["style_distance", "perspective_distance", "task_adherence", "writing_quality", "completion", "format_pass", "copy_pass"]
    media = [None, "blog", "linkedin", "x", "talk"]
    comparisons = {}
    for metric in metrics:
        comparisons[metric] = {}
        for medium in media:
            comparisons[metric]["pooled" if medium is None else medium] = paired(prior, fresh, metric, medium)
    copy_failures = sum(1 for row in fresh.values() if metric_value(row, "copy_pass") == 0)
    prior_answers = {(row["id"], row["medium"]): row for row in read_jsonl(PRIOR_GENERATIONS) if row.get("arm") == "B"}
    fresh_answers = {(row["id"], row["medium"]): row for row in read_jsonl(JOURNAL)}
    fixed = {
        "checkpoint_250": fixed_length(prior_answers),
        "design_a": fixed_length(fresh_answers),
    }
    calibration = calibration_pairs()
    decision = decide(comparisons, gate["writing_calibrated"], copy_failures, calibration)
    fixed_out = {name: {f"{key[0]}|{key[1]}": value for key, value in rows.items()} for name, rows in fixed.items()}
    result = {"scoring": gate, "comparisons": comparisons, "copy_failures": copy_failures, "fixed_length_counts": {name: len(rows) for name, rows in fixed.items()}, "calibration": calibration, "decision": decision}
    (EXP / "metrics/comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics/fixed_length.json").write_text(json.dumps(fixed_out) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
