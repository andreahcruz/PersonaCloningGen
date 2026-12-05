"""Score the new arms with october-2026.v1 and pair them with checkpoint 250."""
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
JOURNAL = EXP / "raw/generations.jsonl"
SCORED = EXP / "metrics/scored_rows.jsonl"
PRIOR = PANEL / "metrics/rows.jsonl"
PRIOR_GENERATIONS = PANEL / "NEW_GENERATIONS.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import CopyIndex, apply_judge_overlay, build_reference_pack, evaluate_row
    from host_finetune.voice_distance import iter_train_texts
    from host_finetune.writing_quality import writing_prompt, writing_quality_gate, writing_quality_unavailable

    traces = read_jsonl(JOURNAL)
    finished = {(row.get("arm"), row.get("id"), row.get("medium")): row for row in read_jsonl(SCORED)}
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
        key = (trace.get("arm"), trace.get("id"), trace.get("medium"))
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
        row["arm"] = trace.get("arm")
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
    if metric == "word_count":
        return (row.get("gates") or {}).get("format", {}).get("word_count")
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


def fixed_length(pack_rows: dict) -> dict:
    from eval_tools.voice_fixed import fixed_length_distance
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS, DEFAULT_DATASET, DEFAULT_GOLD_DISPOSITIONS, load_jsonl
    from host_finetune.unified_eval import build_reference_pack
    from host_finetune.voice_distance import style_distance

    pack = build_reference_pack(load_jsonl(DEFAULT_DATASET), load_jsonl(DEFAULT_ASSIGNMENTS), load_jsonl(DEFAULT_GOLD_DISPOSITIONS), base_controls())
    out = {}
    for key, row in pack_rows.items():
        medium = key[1]
        profile = ((pack.get("media") or {}).get(medium) or {}).get("style_profile") or {}
        if medium not in {"blog", "linkedin"} or not profile or not row.get("answer"):
            continue
        distance, status = fixed_length_distance(row["answer"], 100, lambda text: style_distance(text, profile))
        out[key] = {"style_distance_fixed": distance, "status": status}
    return out


def main() -> None:
    prior_exp = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer"
    traces = read_jsonl(JOURNAL)
    expected = 30 * 4
    if len({(row["id"], row["medium"]) for row in traces if row.get("arm") == "mixed"}) < expected:
        raise RuntimeError(f"mixed generations are incomplete: {len(traces)} < {expected}")
    if len(read_jsonl(SCORED)) >= expected and (EXP / "metrics/writing_calibration.json").is_file():
        saved = json.loads((EXP / "metrics/writing_calibration.json").read_text(encoding="utf-8"))
        gate = {"writing_calibrated": bool(saved.get("calibrated")), "writing_reason": saved.get("reason"), "judge_model": "qwen2.5:14b"}
    else:
        gate = score()
    scored = read_jsonl(SCORED)
    reused = read_jsonl(prior_exp / "metrics/scored_rows.jsonl")
    arms = {
        "mixed": {(row["id"], row["medium"]): row for row in scored if row.get("arm") == "mixed"},
        "blog_only": {(row["id"], row["medium"]): row for row in reused if row.get("arm") == "style"},
        "baseline": {(row["id"], row["medium"]): row for row in reused if row.get("arm") == "baseline"},
        "checkpoint_250": {(row["id"], row["medium"]): row for row in read_jsonl(PRIOR) if row.get("arm") == "B"},
    }
    metrics = ["style_distance", "perspective_distance", "task_adherence", "writing_quality", "completion", "format_pass", "copy_pass", "word_count"]
    media = [None, "blog", "linkedin", "x", "talk"]
    comparisons = {}
    for label, old, new in (
        ("mixed_minus_checkpoint_250", arms["checkpoint_250"], arms["mixed"]),
        ("mixed_minus_blog_only", arms["blog_only"], arms["mixed"]),
        ("mixed_minus_baseline", arms["baseline"], arms["mixed"]),
        ("blog_only_minus_checkpoint_250", arms["checkpoint_250"], arms["blog_only"]),
    ):
        comparisons[label] = {}
        for metric in metrics:
            comparisons[label][metric] = {}
            for medium in media:
                comparisons[label][metric]["pooled" if medium is None else medium] = paired(old, new, metric, medium)
    prior_generations = read_jsonl(prior_exp / "raw/generations.jsonl")
    answers = {
        "checkpoint_250": {(row["id"], row["medium"]): row for row in read_jsonl(PRIOR_GENERATIONS) if row.get("arm") == "B"},
        "mixed": {(row["id"], row["medium"]): row for row in traces if row.get("arm") == "mixed"},
        "blog_only": {(row["id"], row["medium"]): row for row in prior_generations if row.get("arm") == "style"},
        "baseline": {(row["id"], row["medium"]): row for row in prior_generations if row.get("arm") == "baseline"},
    }
    fixed = {name: fixed_length(rows) for name, rows in answers.items()}
    fixed_pairs = {}
    for label, old_name, new_name in (
        ("mixed_minus_checkpoint_250", "checkpoint_250", "mixed"),
        ("mixed_minus_blog_only", "blog_only", "mixed"),
        ("mixed_minus_baseline", "baseline", "mixed"),
    ):
        old, new = fixed[old_name], fixed[new_name]
        diffs, clusters = [], []
        for key, item in new.items():
            if key not in old or item.get("style_distance_fixed") is None or old[key].get("style_distance_fixed") is None:
                continue
            diffs.append(item["style_distance_fixed"] - old[key]["style_distance_fixed"])
            clusters.append(key[0])
        from eval_tools.bootstrap_ci import summarize_paired
        fixed_pairs[label] = summarize_paired(diffs, clusters, n_boot=2000, seed=42)
    result = {
        "scoring": gate,
        "comparisons": comparisons,
        "fixed_length_counts": {name: len(rows) for name, rows in fixed.items()},
        "fixed_length_pairs": fixed_pairs,
        "copy_failures": {
            arm: sum(1 for row in rows.values() if metric_value(row, "copy_pass") == 0)
            for arm, rows in arms.items()
        },
        "gold_exposure": "The 30-topic file is the reused comparison benchmark. TASK-002 found gold-family training exposure. These intervals are benchmark comparisons, not an independent final test.",
        "selection": "Checkpoint 250 remains selected. This run does not replace it.",
        "interpretation": "Mixed-format raw text is a new adapter and a new mixture. It is not a controlled test of social text alone, and it is not evidence that raw-text learning is superior to topic-conditioned SFT.",
    }
    (EXP / "metrics/comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics/fixed_length.json").write_text(json.dumps({
        "pairs": fixed_pairs,
        "counts": result["fixed_length_counts"],
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "scoring": gate,
        "copy_failures": result["copy_failures"],
        "mixed_vs_250_style": comparisons["mixed_minus_checkpoint_250"]["style_distance"]["pooled"],
        "mixed_vs_blog_style": comparisons["mixed_minus_blog_only"]["style_distance"]["pooled"],
        "mixed_vs_250_task": comparisons["mixed_minus_checkpoint_250"]["task_adherence"]["pooled"],
    }, indent=2))


if __name__ == "__main__":
    main()
