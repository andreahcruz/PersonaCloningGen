"""Read-only lineage, overlap, schedule, and preference audit. Does not train."""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "audit"
sys.path.insert(0, str(EXP / "config"))
from train_coverage import coverage_order, learning_rate  # noqa: E402

PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
PASS2_HASH = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PAIRS = EXP / "raw/preference_pairs.jsonl"
CURRICULUM = EXP / "raw/coverage_curriculum.jsonl"
PACKED = EXP / "metrics/coverage_packed.pkl"
LOG = EXP / "metrics/coverage_s2048.jsonl"
CP250_STATE = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/trainer_state.json"


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def holdout(group_id: str) -> bool:
    if not group_id:
        return False
    return int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 40 == 0


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def length_stats(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 1),
        "median": percentile(values, 0.5),
        "p10": percentile(values, 0.1),
        "p90": percentile(values, 0.9),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    found_hash = dir_hash(PASS2)
    if found_hash != PASS2_HASH:
        raise SystemExit(f"pass 2 hash mismatch: {found_hash}")

    frozen = set()
    for row in read_jsonl(FROZEN):
        if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
            frozen.add(str(row["group_id"]))

    eligible = {}
    for row in read_jsonl(ADMITTED):
        source = row.get("source")
        if row.get("split") != "train" or source not in {"blog", "x", "linkedin"}:
            continue
        group = str(row.get("group_id") or "")
        if group in frozen or holdout(group):
            continue
        eligible[row["id"]] = {"source": source, "group_id": group}

    execution = []
    for row in read_jsonl(EXEC):
        if row.get("split") == "train":
            execution.append(row)
    exec_sources = {row.get("source_document_id") for row in execution}
    exec_groups = {row.get("group_id") for row in execution if row.get("group_id")}

    curriculum = list(read_jsonl(CURRICULUM))
    by_id = {row.get("id"): row for row in curriculum}
    packed = pickle.loads(PACKED.read_bytes())
    for row in packed:
        row.pop("input_ids", None)
    order = coverage_order(packed)
    logs = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Source overlap at family level.
    coverage_by_source = defaultdict(list)
    for row in curriculum:
        coverage_by_source[row.get("source_document_id")].append(row)
    families = sorted(set(exec_sources) | set(coverage_by_source) | set(eligible))
    overlap_rows = []
    for source_id in families:
        rows = coverage_by_source.get(source_id, [])
        admitted = eligible.get(source_id)
        overlap_rows.append({
            "source_id": source_id or "",
            "group_id": (rows[0].get("group_id") if rows else None) or (admitted or {}).get("group_id") or "",
            "admitted_medium": (admitted or {}).get("source") or "",
            "in_checkpoint_250_execution": source_id in exec_sources,
            "in_coverage_curriculum": bool(rows),
            "coverage_rows": len(rows),
            "coverage_kinds": "|".join(sorted({row.get("kind") or "" for row in rows})),
            "coverage_media": "|".join(sorted({row.get("medium") or "" for row in rows})),
        })
    write_csv(OUT / "TRAINING_SOURCE_OVERLAP.csv", overlap_rows)

    # Curriculum breakdown. A row has one kind. Medium is separate.
    total_rows = len(packed)
    total_tokens = sum(row["supervised"] for row in packed)
    packed_ids = {row["id"] for row in packed}
    breakdown = []
    for key_name, key in (("medium", "medium"), ("kind", "kind")):
        groups = defaultdict(list)
        for row in packed:
            groups[row.get(key) or ""].append(row)
        for name, rows in sorted(groups.items()):
            tokens = [row["supervised"] for row in rows]
            families_here = {by_id.get(row["id"], {}).get("group_id") for row in rows}
            families_here.discard(None)
            breakdown.append({
                "axis": key_name,
                "category": name,
                "unique_rows": len(rows),
                "unique_source_families": len(families_here),
                "example_visits": len(rows),
                "supervised_tokens": sum(tokens),
                "mean_supervised_tokens": round(statistics.mean(tokens), 1),
                "median_supervised_tokens": percentile(tokens, 0.5),
                "p10_supervised_tokens": percentile(tokens, 0.1),
                "p90_supervised_tokens": percentile(tokens, 0.9),
                "percent_of_rows": round(100 * len(rows) / total_rows, 2),
                "percent_of_supervised_tokens": round(100 * sum(tokens) / total_tokens, 2),
            })
    write_csv(OUT / "COVERAGE_CURRICULUM_BREAKDOWN.csv", breakdown)

    # Actual order, one row per visit.
    visit_rows = []
    for index, row in enumerate(order):
        step = index // 4 + 1
        record = logs[step - 1] if step - 1 < len(logs) else {}
        visit_rows.append({
            "step": step,
            "slot": index % 4,
            "row_id": row["id"],
            "medium": row.get("medium") or "",
            "kind": row.get("kind") or "",
            "topic": row.get("topic") or "",
            "group_id": row.get("group_id") or "",
            "supervised_tokens": row["supervised"],
            "learning_rate": record.get("lr", ""),
            "step_loss": record.get("loss", ""),
        })
    write_csv(OUT / "ACTUAL_TRAINING_ORDER.csv", visit_rows)

    def window_report(start_step: int, end_step: int) -> dict:
        chunk = visit_rows[(start_step - 1) * 4:end_step * 4]
        step_logs = logs[start_step - 1:end_step]
        media_rows = Counter(row["medium"] for row in chunk)
        media_tokens = Counter()
        kind_rows = Counter(row["kind"] for row in chunk)
        for row in chunk:
            media_tokens[row["medium"]] += int(row["supervised_tokens"])
        topic_rows = sum(1 for row in chunk if row["kind"] == "topic")
        long_tokens = sum(int(row["supervised_tokens"]) for row in chunk if row["medium"] in {"blog", "dear_saastr", "qa", "opening", "continuation"})
        total = sum(int(row["supervised_tokens"]) for row in chunk) or 1
        longest_medium = 1
        run = 1
        for previous, current in zip(chunk, chunk[1:]):
            run = run + 1 if current["medium"] == previous["medium"] else 1
            longest_medium = max(longest_medium, run)
        rates = [float(row["lr"]) for row in step_logs]
        losses = [float(row["loss"]) for row in step_logs]
        return {
            "steps": f"{start_step}-{end_step}",
            "examples": len(chunk),
            "media_rows": dict(media_rows),
            "media_tokens": dict(media_tokens),
            "kind_rows": dict(kind_rows),
            "topic_rows": topic_rows,
            "long_token_share": round(long_tokens / total, 4),
            "learning_rate_min": min(rates) if rates else None,
            "learning_rate_max": max(rates) if rates else None,
            "learning_rate_mean": round(statistics.mean(rates), 8) if rates else None,
            "loss_mean": round(statistics.mean(losses), 4) if losses else None,
            "longest_consecutive_medium": longest_medium,
        }

    total_steps = len(logs)
    cuts = [1, int(round(total_steps * 0.10)), int(round(total_steps * 0.25)), int(round(total_steps * 0.50)), int(round(total_steps * 0.75)), total_steps]
    intervals = [window_report(cuts[i] + (0 if i == 0 else 1), cuts[i + 1]) for i in range(5)]
    rolling = [window_report(start, min(total_steps, start + 99)) for start in range(1, total_steps + 1, 100)]

    # Proposed interleaved order: same rows, one visit, round-robin strata.
    strata_names = ["blog", "x", "linkedin", "opening", "continuation", "dear_saastr", "qa", "topic", "dense", "realization", "guided", "style"]
    strata = {name: [] for name in strata_names}
    for row in packed:
        if row["kind"] == "topic":
            strata["topic"].append(row)
        elif row["kind"] == "dense":
            strata["dense"].append(row)
        elif row["kind"] == "realization":
            strata["realization"].append(row)
        elif row["kind"] == "guided":
            strata["guided"].append(row)
        elif row["kind"] == "style":
            strata["style"].append(row)
        elif row.get("medium") in strata:
            strata[row["medium"]].append(row)
        else:
            strata["blog"].append(row)
    for name, rows in strata.items():
        rows.sort(key=lambda item: hashlib.sha256(f"{name}:{item['id']}".encode()).hexdigest())
    # Proportional interleaving: every stratum stays near its global share.
    # One visit each. No new rows and no resampling.
    buckets = {name: rows[:] for name, rows in strata.items()}
    for rows in buckets.values():
        rows.reverse()
    proposed = []
    recent_groups: list[str] = []
    recent_strata: list[str] = []
    totals = {name: len(rows) for name, rows in buckets.items()}
    target_total = sum(totals.values())
    seen = Counter()

    def stratum_of(row: dict) -> str:
        if row["kind"] in {"topic", "dense", "realization", "guided", "style"}:
            return row["kind"]
        return row.get("medium") or "blog"

    while len(proposed) < target_total:
        progress = len(proposed) + 1
        best_name = None
        best_score = None
        for name, rows in buckets.items():
            if not rows:
                continue
            deficit = totals[name] * progress / target_total - seen[name]
            if recent_strata and name == recent_strata[-1]:
                deficit -= 0.35
            if best_score is None or deficit > best_score:
                best_score = deficit
                best_name = name
        pool = buckets[best_name]
        pick_at = len(pool) - 1
        for offset, candidate in enumerate(reversed(pool[-12:])):
            if (candidate.get("group_id") or "") not in recent_groups[-8:]:
                pick_at = len(pool) - 1 - offset
                break
        chosen = pool.pop(pick_at)
        proposed.append(chosen)
        seen[stratum_of(chosen)] += 1
        recent_groups.append(chosen.get("group_id") or "")
        recent_strata.append(stratum_of(chosen))
    proposed_rows = []
    for index, row in enumerate(proposed):
        proposed_rows.append({
            "position": index,
            "step": index // 4 + 1,
            "slot": index % 4,
            "row_id": row["id"],
            "medium": row.get("medium") or "",
            "kind": row.get("kind") or "",
            "topic": row.get("topic") or "",
            "group_id": row.get("group_id") or "",
            "supervised_tokens": row["supervised"],
            "stratum": stratum_of(row),
        })
    write_csv(OUT / "PROPOSED_INTERLEAVED_ORDER.csv", proposed_rows)
    proposed_media = []
    block = max(1, len(proposed) // 5)
    for index in range(5):
        chunk = proposed[index * block:(index + 1) * block if index < 4 else None]
        proposed_media.append(dict(Counter(row.get("medium") for row in chunk)))

    # Preferences.
    pairs = list(read_jsonl(PAIRS))
    pref_rows = []
    for pair in pairs:
        chosen_words = len((pair.get("chosen") or "").split())
        rejected_words = len((pair.get("rejected") or "").split())
        prompt = pair.get("prompt") or ""
        pref_rows.append({
            "id": pair["id"],
            "medium": pair.get("medium") or "",
            "kind": pair.get("kind") or "",
            "corruption": pair.get("corruption") or "",
            "source_document_id": pair.get("source_document_id") or "",
            "chosen_words": chosen_words,
            "rejected_words": rejected_words,
            "rejected_shorter": rejected_words < chosen_words,
            "prompt_contains_supplied_figures": "supplied figures" in prompt.casefold(),
            "prompt_contains_dollar": "$" in prompt,
            "same_prompt_for_both": True,
        })
    write_csv(OUT / "DPO_PREFERENCE_DISTRIBUTION.csv", pref_rows)

    cp250 = {}
    if CP250_STATE.is_file():
        state = json.loads(CP250_STATE.read_text(encoding="utf-8"))
        cp250 = {
            "global_step": state.get("global_step"),
            "epoch": state.get("epoch"),
            "train_runtime_seconds": (state.get("log_history") or [{}])[-1].get("train_runtime") if False else None,
            "best_metric": state.get("best_metric"),
            "best_global_step": state.get("best_global_step"),
            "keys": sorted(state.keys()),
        }
        history = state.get("log_history") or []
        if history:
            cp250["last_log"] = {key: history[-1].get(key) for key in ("epoch", "train_runtime", "train_loss", "train_samples_per_second") if key in history[-1]}
            cp250["eval_losses"] = [row.get("eval_loss") for row in history if "eval_loss" in row]

    summary = {
        "pass2_hash_verified": found_hash,
        "eligible_admitted": dict(Counter(row["source"] for row in eligible.values())),
        "execution_train_rows": len(execution),
        "execution_unique_sources": len(exec_sources),
        "execution_unique_groups": len(exec_groups),
        "curriculum_rows": len(curriculum),
        "packed_rows": len(packed),
        "dropped_over_2048": len(curriculum) - len(packed_ids),
        "order_rows": len(order),
        "logged_steps": len(logs),
        "unique_visited": len({row["id"] for row in order}),
        "supervised_tokens": sum(row["supervised"] for row in order),
        "prompt_tokens_not_logged": "prompt lengths were used for masking and were not written to the step log",
        "intervals": intervals,
        "rolling_100_step_count": len(rolling),
        "rolling_100": rolling,
        "proposed_interval_media_rows": proposed_media,
        "proposed_rows": len(proposed),
        "preference_pairs": len(pairs),
        "preference_by_corruption": dict(Counter(row["corruption"] for row in pref_rows)),
        "preference_by_medium": dict(Counter(row["medium"] for row in pref_rows)),
        "preference_by_kind": dict(Counter(row["kind"] for row in pref_rows)),
        "figures_prompts_with_supplied_note": sum(row["prompt_contains_supplied_figures"] for row in pref_rows),
        "checkpoint_250_trainer_state": cp250,
        "execution_sources_in_coverage": len(exec_sources & set(coverage_by_source)),
        "execution_sources_absent": len(exec_sources - set(coverage_by_source)),
        "coverage_sources_new": len(set(coverage_by_source) - exec_sources - {None}),
        "eligible_sources_absent_from_coverage": len(set(eligible) - set(coverage_by_source)),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "packed": summary["packed_rows"],
        "visited": summary["unique_visited"],
        "steps": summary["logged_steps"],
        "execution_overlap_sources": summary["execution_sources_in_coverage"],
        "execution_absent": summary["execution_sources_absent"],
        "new_sources": summary["coverage_sources_new"],
        "eligible_absent": summary["eligible_sources_absent_from_coverage"],
        "pairs": summary["preference_pairs"],
        "pass2": found_hash == PASS2_HASH,
    }), flush=True)


if __name__ == "__main__":
    main()
