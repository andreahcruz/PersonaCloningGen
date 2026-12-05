"""Missing 120-cell architecture arms only.

Reuses the October decoding window, the frozen gold file, and the saved
historical rows. Does not train, rebuild an index, or edit another experiment.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EXP = ROOT / "experiments" / "EXP-20261114-004-architecture-panel"
ADAPTER = (
    ROOT
    / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
)
ADAPTER_SHA = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
GOLD_SHA = "d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e"
PERSONA = ROOT / "data/persona_profile.json"
SPECS = ROOT / "formats/format_specs.yaml"
HISTORICAL = {
    "base_retrieval_off": ROOT / "docs/evaluation/examples/data/architecture/kevin_base_llama31_rows.jsonl",
    "base_dense_retrieval": ROOT / "docs/evaluation/examples/data/architecture/colab_personarag_seed42_rows.jsonl",
    "relabel_retrieval_off": ROOT / "docs/evaluation/examples/data/relabel_rag_off_rows.jsonl",
    "relabel_dense_retrieval": ROOT / "experiments/EXP-20261005-003-relabel-rag-final/metrics/rows.jsonl",
}
JOURNAL = EXP / "NEW_GENERATIONS.jsonl"
SCORED = EXP / "metrics" / "rows.jsonl"
EVIDENCE = EXP / "raw" / "evidence_cache.json"
INDEX_DOCS = 21193


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def cell_key(row: dict) -> tuple:
    return (row.get("arm"), row.get("id"), row.get("medium"))


def done_keys() -> set[tuple]:
    return {cell_key(row) for row in read_jsonl(JOURNAL)}


def git_state() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False)
    return {"commit": commit.stdout.strip(), "dirty": bool(dirty.stdout.strip())}


def running_workers() -> list[str]:
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Where-Object { $_.CommandLine -match 'finetune|EXP-20261114-004|config\\\\worker.py' } | "
        "ForEach-Object { $_.ProcessId.ToString() + ' ' + $_.CommandLine }"
    )
    found = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=False)
    me = {str(os.getpid()), str(os.getppid())}
    lines = []
    for line in found.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        head = stripped.split(" ", 1)[0]
        if head in me:
            continue
        if "EXP-20261114-004" in stripped and "--preflight-only" in stripped:
            continue
        lines.append(stripped[:240])
    return lines


def persona_prompts(gold: list[dict]) -> tuple[dict, list[tuple[str, str, str]]]:
    import generate as demo
    from host_finetune.compare_adapters import MEDIUMS

    profile = demo.load_persona(PERSONA)
    summary = demo.summarize_persona(profile)
    built = []
    for row in gold:
        for medium in MEDIUMS:
            spec = demo.load_format_spec(SPECS, medium["format"])
            text = demo.build_prompt(
                spec,
                summary,
                row["topic"],
                row.get("audience") or "",
                row.get("goal") or "",
                row.get("cta") or "",
                "",
            )
            built.append((row["id"], medium["medium"], text))
    return {"persona_sha256": sha256_file(PERSONA), "summary": summary}, built


def prompt_fits(built: list[tuple[str, str, str]], tokenizer) -> list[dict]:
    from host_finetune.compare_adapters import MAX_SEQ_LENGTH, MEDIUMS

    budgets = {item["medium"]: item["max_new_tokens"] for item in MEDIUMS}
    blocked = []
    for gold_id, medium, text in built:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        count = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        room = count + budgets[medium]
        if room > MAX_SEQ_LENGTH:
            blocked.append({"id": gold_id, "medium": medium, "prompt_tokens": count, "with_budget": room})
    return blocked


def write_manifest(plan: dict) -> None:
    lines = [
        "# Comparison manifest",
        "",
        "The 30-topic file is the existing comparison benchmark. It has known training-family exposure (TASK-002, DEC-012). It is not an untouched final test.",
        "",
        "## Existing cells, reused",
        "",
        "These rows were not regenerated or rescored.",
        "",
        "| Arm | Cells | Source |",
        "| --- | ---: | --- |",
    ]
    for name, item in plan["historical"].items():
        lines.append(f"| {name} | {item['n']} | `{item['path']}` |")
    lines.extend([
        "",
        "The base-plus-dense arm is train-only dense retrieval on the unmodified model. It is not an implementation of the PersonaRAG paper. The LightRAG F-REL arm is a graph hybrid, not ontology-grounded retrieval. Its published scores stay in the Model F handoff and are not recomputed here.",
        "",
        "## Missing cells",
        "",
        "| Arm | What it is | Status |",
        "| --- | --- | --- |",
        f"| A | Base Llama 3.1 8B Instruct, structured persona prompt from `generate.py`, retrieval off | {plan['arm_a']['status']} |",
        "| B | Checkpoint 250, historical one-line prompt, retrieval off | missing, to generate |",
        "| C | Checkpoint 250 plus the historical v1 train-only index, top 4, atomic evidence | missing, to generate |",
        "",
        "## Not used",
        "",
        "- The 24-prompt November suite is a different prompt set and is not copied into this panel.",
        "- The staged adapter from EXP-20261114-003 is not a candidate.",
        "- `rag_active.json` currently selects v2. Arm C uses v1 explicitly.",
        "",
    ])
    if plan["arm_a"]["blocked"]:
        lines.append("Arm A is blocked. " + plan["arm_a"]["reason"])
        lines.append("")
    (EXP / "COMPARISON_MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")


def write_frozen(plan: dict) -> None:
    payload = {
        "experiment_id": "EXP-20261114-004-architecture-panel",
        "evaluator": "october-2026.v1",
        "schema": "unified_eval.v1",
        "gold_eval_sha256": plan["gold_sha256"],
        "gold_topics": 30,
        "media": ["blog", "linkedin", "x", "talk"],
        "decoding": plan["decoding"],
        "seed": "42 + topic_index * 4 + medium_index",
        "context_limit": 2048,
        "base_model": plan["base_model"],
        "adapter": {
            "path": str(ADAPTER.relative_to(ROOT)).replace("\\", "/"),
            "sha256": plan["adapter_sha256"],
            "used_by": ["B", "C"],
        },
        "persona_profile_sha256": plan["persona_sha256"],
        "persona_prompt": "generate.py build_prompt with an empty context block. Used only by arm A.",
        "retrieval": {
            "version": "v1",
            "path": "host_finetune/output/chroma_lemkin_train_only",
            "collection": "lemkin_train_only",
            "documents": plan["index_documents"],
            "top_k": 4,
            "embedding_model": "nomic-embed-text",
            "evidence": "atomic evidence through compare_adapters.generate",
            "active_pointer_ignored": "host_finetune/rag_active.json selects v2",
        },
        "judge": {"model": "qwen2.5:14b", "temperature": 0, "blinded": True, "candidate_family": "llama"},
        "git": plan["git"],
    }
    (EXP / "FROZEN_CONFIGURATION.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def preflight() -> dict:
    from host_finetune.compare_adapters import (
        GENERATION_SEED,
        MAX_SEQ_LENGTH,
        MEDIUMS,
        REPETITION_PENALTY,
        TEMPERATURE,
        TOP_P,
        load_gold,
    )
    from host_finetune.rag_runtime import V1_COLLECTION, V1_DIR

    gold_sha = sha256_file(GOLD)
    adapter_sha = sha256_file(ADAPTER / "adapter_model.safetensors")
    if gold_sha != GOLD_SHA:
        raise SystemExit(f"gold file hash changed: {gold_sha}")
    if adapter_sha != ADAPTER_SHA:
        raise SystemExit(f"adapter hash changed: {adapter_sha}")
    historical = {}
    for name, path in HISTORICAL.items():
        rows = read_jsonl(path)
        if len(rows) != 120:
            raise SystemExit(f"{name} has {len(rows)} rows, expected 120")
        historical[name] = {"n": len(rows), "path": str(path.relative_to(ROOT)).replace("\\", "/")}
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(V1_DIR), settings=Settings(anonymized_telemetry=False))
    count = client.get_collection(V1_COLLECTION).count()
    if count != INDEX_DOCS:
        raise SystemExit(f"v1 index has {count} documents, expected {INDEX_DOCS}")
    others = running_workers()
    if any("finetune" in line or "EXP-20261114-004" in line for line in others):
        raise SystemExit("another worker is running: " + " | ".join(others))
    gold = load_gold()
    persona, built = persona_prompts(gold)
    from transformers import AutoTokenizer

    base = json.loads((ADAPTER / "adapter_config.json").read_text(encoding="utf-8"))["base_model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    blocked = prompt_fits(built, tokenizer)
    arm_a = {
        "blocked": bool(blocked),
        "status": "blocked" if blocked else "missing, to generate",
        "reason": (
            f"{len(blocked)} structured prompts do not fit in {MAX_SEQ_LENGTH} with the historical budget. "
            "The historical window was not widened."
            if blocked
            else ""
        ),
        "examples": blocked[:5],
    }
    plan = {
        "gold_sha256": gold_sha,
        "adapter_sha256": adapter_sha,
        "base_model": base,
        "persona_sha256": persona["persona_sha256"],
        "historical": historical,
        "arm_a": arm_a,
        "index_documents": count,
        "git": git_state(),
        "decoding": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
            "seed_base": GENERATION_SEED,
            "max_seq_length": MAX_SEQ_LENGTH,
            "budgets": {item["medium"]: item["max_new_tokens"] for item in MEDIUMS},
        },
    }
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "raw").mkdir(exist_ok=True)
    (EXP / "metrics").mkdir(exist_ok=True)
    write_manifest(plan)
    write_frozen(plan)
    (EXP / "raw" / "preflight.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"preflight": "pass", "arm_a_blocked": arm_a["blocked"], "index": count}), flush=True)
    return plan


def record(trace: dict, arm: str) -> None:
    trace = dict(trace)
    trace["arm"] = arm
    if not trace.get("medium"):
        append_jsonl(EXP / "raw" / "skipped.jsonl", trace)
        return
    if cell_key(trace) in done_keys():
        return
    append_jsonl(JOURNAL, trace)


def missing_topics(gold: list[dict], arm: str) -> list[tuple[int, dict]]:
    done = done_keys()
    from host_finetune.compare_adapters import MEDIUMS

    pending = []
    for index, row in enumerate(gold):
        if any((arm, row["id"], medium["medium"]) not in done for medium in MEDIUMS):
            pending.append((index, row))
    return pending


def generate_adapter_arms(plan: dict) -> None:
    from host_finetune.compare_adapters import generate, load_generator, load_gold
    from host_finetune.rag_runtime import V1_COLLECTION, V1_DIR

    gold = load_gold()
    pending_b = missing_topics(gold, "B")
    pending_c = missing_topics(gold, "C")
    if not pending_b and not pending_c:
        print("adapter arms already complete", flush=True)
        return
    loaded = load_generator(ADAPTER, "4bit")
    cache = {}
    if EVIDENCE.is_file():
        cache = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    try:
        if pending_b:
            print(f"arm B topics {len(pending_b)}", flush=True)
            generate(
                ADAPTER, gold, retriever=None, seed_base=42, topic_rows=pending_b,
                quantization="4bit", loaded=loaded, unload=False, on_trace=lambda row: record(row, "B"),
            )
        if pending_c:
            import argparse
            from host_finetune.compare_adapters import build_runtime_retriever

            args = argparse.Namespace(
                collection=V1_COLLECTION,
                chroma_path=V1_DIR,
                rag_version_resolved="v1",
                k=4,
                ollama_base=os.environ.get("OLLAMA_BASE", "http://localhost:11434"),
                embed_model="nomic-embed-text",
            )
            retriever = build_runtime_retriever(args)
            print(f"arm C topics {len(pending_c)}", flush=True)
            generate(
                ADAPTER, gold, retriever=retriever, seed_base=42, topic_rows=pending_c,
                quantization="4bit", loaded=loaded, unload=False, evidence_cache=cache,
                on_trace=lambda row: record(row, "C"),
            )
            EVIDENCE.write_text(json.dumps(cache) + "\n", encoding="utf-8")
    finally:
        model = loaded[0]
        del loaded
        del model
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def generate_prompt_arm(plan: dict) -> None:
    if plan["arm_a"]["blocked"]:
        print("arm A blocked", plan["arm_a"]["reason"], flush=True)
        return
    from host_finetune.compare_adapters import (
        MEDIUMS,
        _append_generation,
        _attach_numeric,
        _complete_once,
        load_gold,
    )
    import generate as demo
    from unsloth import FastLanguageModel

    gold = load_gold()
    pending = missing_topics(gold, "A")
    if not pending:
        print("arm A already complete", flush=True)
        return
    prompts = {(item[0], item[1]): item[2] for item in persona_prompts(gold)[1]}
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=plan["base_model"], max_seq_length=2048, dtype=None, load_in_4bit=True
    )
    FastLanguageModel.for_inference(model)
    print(f"arm A topics {len(pending)}", flush=True)
    try:
        for topic_index, row in pending:
            for medium_index, medium in enumerate(MEDIUMS):
                if ("A", row["id"], medium["medium"]) in done_keys():
                    continue
                seed = 42 + topic_index * len(MEDIUMS) + medium_index
                instruction = prompts[(row["id"], medium["medium"])]
                started = time.perf_counter()
                first = _attach_numeric(
                    _complete_once(model, tokenizer, instruction, seed, medium["max_new_tokens"], [], False),
                    row["topic"], [], False,
                )
                traces = []
                _append_generation(
                    traces, row, medium, instruction, None, first, None, False,
                    {"latency_seconds": round(time.perf_counter() - started, 3), "prompt_family": "structured_persona_v1"},
                )
                record(traces[-1], "A")
    finally:
        del model
        gc.collect()


def score_new() -> dict:
    from host_finetune.claim_judge import (
        EvidenceIndex,
        claim_prompt,
        evidence_documents,
        evidence_report,
        parse_claims,
        rag_grounding_report,
        stance_report,
    )
    from host_finetune.eval_gold_rag import load_format_specs
    from host_finetune.judge_client import DEFAULT_JUDGE_MODEL, judge_family
    from host_finetune.rescore_evidence import (
        calibration_samples,
        judge_json,
        load_cache,
        passages_for,
        stance_control,
        writing_record,
    )
    from host_finetune.rescore_unified import base_controls
    from host_finetune.train_only_index import (
        DEFAULT_ASSIGNMENTS,
        DEFAULT_DATASET,
        DEFAULT_GOLD_DISPOSITIONS,
        load_jsonl,
    )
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
    cache_path = EXP / "raw" / "judge_cache.jsonl"
    cache = load_cache(cache_path)
    samples = calibration_samples(documents, model, base_url, cache, cache_path)
    writing_gate = writing_quality_gate(samples)
    stance_gate = stance_control(index, model, base_url, cache, cache_path)
    (EXP / "metrics" / "writing_calibration.json").write_text(json.dumps(writing_gate, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics" / "stance_calibration.json").write_text(json.dumps(stance_gate, indent=2) + "\n", encoding="utf-8")
    pack = build_reference_pack(dataset, assignments, dispositions, base_controls())
    pack["writing_quality_calibration"] = {"calibrated": writing_gate["calibrated"], "role": writing_gate["role"]}
    copy_index = CopyIndex(iter_train_texts(dataset, assignments))
    specs = load_format_specs(SPECS)
    print("writing", writing_gate.get("role"), writing_gate.get("reason"), flush=True)
    for done, trace in enumerate(traces, start=1):
        key = cell_key(trace)
        if key in finished:
            continue
        if "query" not in trace:
            trace = {**trace, "query": trace.get("topic", "")}
        base = evaluate_row(trace, pack, copy_index, specs)
        draft = (trace.get("answer") or "")[:1800]
        topic = trace.get("topic") or ""
        medium = trace.get("medium") or ""
        if writing_gate.get("calibrated"):
            writing_parsed = judge_json(writing_prompt(draft, topic, medium), model, base_url, 220, cache, cache_path, "writing")
            writing = writing_record(writing_parsed, writing_gate["role"], True, model)
        else:
            writing = writing_quality_unavailable("writing_judge_failed_sanity_check")
            writing["role"] = "diagnostic_only"
            writing["calibrated"] = False
        retrieved = passages_for(trace)
        evidence_hits = index.search(f"{topic}\n{draft[:900]}", medium, k=4)
        evidence_text = [hit["text"][:650] for hit in evidence_hits]
        claim_parsed = judge_json(
            claim_prompt(draft, topic, retrieved, evidence_text), model, base_url, 520, cache, cache_path, "claims"
        )
        claims = parse_claims(claim_parsed, retrieved is not None)
        row = apply_judge_overlay(
            base, writing, rag_grounding_report(claims, retrieved is not None),
            evidence_report(claims, len(evidence_text)), stance_report(claims),
            writing_role=writing_gate["role"], writing_calibrated=bool(writing_gate["calibrated"]),
            stance_role=stance_gate["role"],
        )
        row["arm"] = trace["arm"]
        row["source_experiment"] = "EXP-20261114-004-architecture-panel"
        row["model"] = {"A": "structured_persona_prompt", "B": "checkpoint_250", "C": "checkpoint_250_dense"}[trace["arm"]]
        append_jsonl(SCORED, row)
        finished[key] = row
        print(f"scored {done}/{len(traces)} {key}", flush=True)
    return {
        "writing_calibrated": bool(writing_gate.get("calibrated")),
        "writing_reason": writing_gate.get("reason"),
        "judge_model": model,
        "judge_family": judge_family(model),
        "n_scored": len(finished),
    }


def value(row: dict, metric: str):
    if metric == "style_distance":
        style = row.get("persona_style") or {}
        return style.get("distance")
    if metric == "perspective_distance":
        return (row.get("perspective_fidelity") or {}).get("distance")
    if metric == "task_adherence":
        return (row.get("task_adherence") or {}).get("score")
    if metric == "writing_quality":
        writing = row.get("writing_quality") or {}
        if not writing.get("available") or not writing.get("calibrated"):
            return None
        return writing.get("mean")
    if metric == "rag_grounding":
        grounding = row.get("grounding") or {}
        if not grounding.get("applicable"):
            return None
        return grounding.get("rag_grounding")
    if metric == "completion":
        return 1.0 if (row.get("gates") or {}).get("completion", {}).get("pass") else 0.0
    if metric == "format_pass":
        return 1.0 if (row.get("gates") or {}).get("format", {}).get("pass") else 0.0
    if metric == "copy_pass":
        return 1.0 if (row.get("gates") or {}).get("copying_memorization", {}).get("pass") else 0.0
    return None


def pair(left: dict[tuple, dict], right: dict[tuple, dict], metric: str, medium: str | None = None) -> dict:
    from eval_tools.bootstrap_ci import summarize_paired

    diffs = []
    clusters = []
    for key, new in right.items():
        old = left.get(key)
        if old is None:
            continue
        if medium is not None and key[1] != medium:
            continue
        a = value(old, metric)
        b = value(new, metric)
        if a is None or b is None:
            continue
        diffs.append(b - a)
        clusters.append(key[0])
    summary = summarize_paired(diffs, clusters, n_boot=2000, seed=42)
    if diffs:
        ranked = sorted(zip(clusters, diffs), key=lambda item: abs(item[1]), reverse=True)
        summary["largest_abs_topic"] = {"topic": ranked[0][0], "diff": round(ranked[0][1], 4)}
        by_topic = {}
        for topic, diff in zip(clusters, diffs):
            by_topic.setdefault(topic, []).append(diff)
        topic_means = {topic: sum(items) / len(items) for topic, items in by_topic.items()}
        overall = sum(diffs) / len(diffs)
        shifts = []
        for topic in topic_means:
            kept = [diff for other, diff in zip(clusters, diffs) if other != topic]
            if kept:
                shifts.append((topic, abs(sum(kept) / len(kept) - overall)))
        shifts.sort(key=lambda item: item[1], reverse=True)
        summary["most_influential_topic"] = {"topic": shifts[0][0], "mean_shift": round(shifts[0][1], 4)} if shifts else None
    return summary


def index_rows(rows: list[dict]) -> dict[tuple, dict]:
    return {(row["id"], row["medium"]): row for row in rows}


def arm_means(rows: list[dict]) -> dict:
    metrics = ["style_distance", "perspective_distance", "task_adherence", "writing_quality", "rag_grounding", "completion", "format_pass", "copy_pass"]
    out = {"n": len(rows)}
    for metric in metrics:
        values = [value(row, metric) for row in rows]
        kept = [item for item in values if item is not None]
        out[metric] = {"n": len(kept), "mean": round(sum(kept) / len(kept), 4) if kept else None}
    return out


def compare(score_meta: dict) -> dict:
    new = {}
    for row in read_jsonl(SCORED):
        new.setdefault(row["arm"], []).append(row)
    historical = {name: read_jsonl(path) for name, path in HISTORICAL.items()}
    indexed = {name: index_rows(rows) for name, rows in historical.items()}
    new_index = {arm: index_rows(rows) for arm, rows in new.items()}
    contrasts = {
        "B_minus_relabel_off": ("relabel_retrieval_off", "B"),
        "C_minus_B": ("B", "C"),
        "C_minus_relabel_dense": ("relabel_dense_retrieval", "C"),
        "A_minus_base": ("base_retrieval_off", "A"),
    }
    metrics = ["style_distance", "perspective_distance", "task_adherence", "completion", "format_pass", "copy_pass", "rag_grounding", "writing_quality"]
    paired = {}
    for label, (left_name, right_name) in contrasts.items():
        if right_name not in new_index:
            continue
        left = indexed[left_name] if left_name in indexed else new_index[left_name]
        right = new_index[right_name]
        paired[label] = {}
        for metric in metrics:
            paired[label][metric] = {"all": pair(left, right, metric)}
            for medium in ("blog", "linkedin", "x", "talk"):
                paired[label][metric][medium] = pair(left, right, metric, medium)
    stops = {}
    for row in read_jsonl(JOURNAL):
        bucket = stops.setdefault(row["arm"], {"n": 0, "early_eos": 0, "length": 0})
        bucket["n"] += 1
        if row.get("early_eos"):
            bucket["early_eos"] += 1
        if row.get("stop_reason") == "length":
            bucket["length"] += 1
    result = {
        "historical_means": {name: arm_means(rows) for name, rows in historical.items()},
        "new_means": {arm: arm_means(rows) for arm, rows in new.items()},
        "paired_new_minus_reference": paired,
        "stops": stops,
        "scoring": score_meta,
        "fixed_length_style": "unavailable. The frozen scored rows do not carry style_distance_fixed, and the Kevin reference checkout is not in this workspace.",
        "gold_exposure": "The 30-topic file has known training-family exposure. TASK-002 and DEC-012 keep it as this benchmark. It is not a fully independent test.",
    }
    (EXP / "metrics" / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = read_jsonl(SCORED)
    (EXP / "METRICS.json").write_text(json.dumps({"scoring": score_meta, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    return result


def fmt(item: dict) -> str:
    if not item or item.get("mean_diff") is None:
        return "no eligible pairs"
    return (
        f"n={item['n']} topics={item['n_clusters']} mean {item['mean_diff']:.4f} "
        f"median {item['median_diff']:.4f} CI [{item['ci_low']:.4f}, {item['ci_high']:.4f}]"
    )


def write_reports(result: dict, plan: dict) -> None:
    def cell(contrast: str, metric: str) -> str:
        found = result["paired_new_minus_reference"].get(contrast, {}).get(metric, {}).get("all")
        return fmt(found)

    text = [
        "# Architecture comparison",
        "",
        "Established historical rows were reused. New findings are only the paired differences below. The gold file has known training-family exposure, so none of these differences is a fully independent test.",
        "",
        "## Historical means, recomputed from the saved rows",
        "",
        "```json",
        json.dumps(result["historical_means"], indent=2),
        "```",
        "",
        "## New arms",
        "",
        "```json",
        json.dumps(result["new_means"], indent=2),
        "```",
        "",
        "Stop counts are in the comparison file. A length stop is the historical token budget, not a sentence ending. Early EOS follows the existing half-budget rule.",
        "",
        "## New paired differences",
        "",
        "A positive style or perspective difference is farther from the author profile. A positive task, completion, format, or grounding difference is higher.",
        "",
        f"- Checkpoint 250 minus October relabel, retrieval off, style: {cell('B_minus_relabel_off', 'style_distance')}",
        f"- Same contrast, perspective: {cell('B_minus_relabel_off', 'perspective_distance')}",
        f"- Same contrast, task adherence: {cell('B_minus_relabel_off', 'task_adherence')}",
        f"- Same contrast, completion: {cell('B_minus_relabel_off', 'completion')}",
        f"- Same contrast, format: {cell('B_minus_relabel_off', 'format_pass')}",
        f"- Checkpoint 250 dense minus checkpoint 250, grounding: {cell('C_minus_B', 'rag_grounding')}",
        f"- Same contrast, style: {cell('C_minus_B', 'style_distance')}",
        f"- Checkpoint 250 dense minus relabel dense, grounding: {cell('C_minus_relabel_dense', 'rag_grounding')}",
        f"- Same contrast, style: {cell('C_minus_relabel_dense', 'style_distance')}",
        f"- Structured prompt minus unmodified base, style: {cell('A_minus_base', 'style_distance')}",
        f"- Same contrast, task adherence: {cell('A_minus_base', 'task_adherence')}",
        "",
        f"Writing quality: {result['scoring']['writing_reason']}. Fixed-length style: {result['fixed_length_style']}",
        "",
        "Format-specific intervals and the most influential topic for each contrast are in `metrics/comparison.json`. Intervals with fewer than five topic clusters are descriptive.",
        "",
        "F-REL remains the measured graph system from the Model F handoff. It was not rerun. It is not an ontology.",
        "",
    ]
    (EXP / "ARCHITECTURE_COMPARISON.md").write_text("\n".join(text), encoding="utf-8")
    (EXP / "raw" / "report_inputs.json").write_text(json.dumps({"plan_arm_a": plan["arm_a"], "stops": result["stops"]}, indent=2) + "\n", encoding="utf-8")


def write_manifest_yaml(score_meta: dict) -> None:
    import torch

    git = git_state()
    lines = [
        "experiment_id: EXP-20261114-004-architecture-panel",
        f"timestamp: {datetime.now(timezone.utc).isoformat()}",
        "status: measured",
        "execution_commands:",
        "  - host_finetune/.venv/Scripts/python.exe -u experiments/EXP-20261114-004-architecture-panel/config/worker.py",
        "git:",
        f"  commit: {git['commit']}",
        f"  dirty: {str(git['dirty']).lower()}",
        "data:",
        "  source_manifest: data/openai_ft/lemkin_gold_eval.jsonl",
        f"  source_hashes: {GOLD_SHA}",
        "  processed_dataset_hash: unchanged historical train-only rows",
        "  split_manifest_hash: unchanged historical split",
        f"  gold_eval_hash: {GOLD_SHA}",
        "rag:",
        f"  persona_profile_hash: {sha256_file(PERSONA)}",
        "  chroma_collection: lemkin_train_only",
        "  index_version_or_snapshot: v1 host_finetune/output/chroma_lemkin_train_only",
        "  embedding_model: nomic-embed-text",
        "model:",
        "  model_name: unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        f"  model_or_adapter_hash: {ADAPTER_SHA}",
        "  config: checkpoint-250 rank 16 alpha 32; arms A no adapter, B retrieval off, C v1 top-4",
        "  random_seed: 42 plus topic index times 4 plus medium index",
        "evaluation:",
        f"  evaluator_commit: {git['commit']}",
        f"  judge_model: {score_meta.get('judge_model')}",
        "  judge_config: temperature 0, blinded, candidate family llama, october-2026.v1",
        "environment:",
        f"  python_version: {platform.python_version()}",
        f"  package_snapshot: torch {torch.__version__}; no dependency upgrade",
        "  hardware: local Windows GPU used by the Unsloth 4-bit loader",
        "warnings:",
        "  - The 30-topic gold file has known training-family exposure.",
        "  - Historical rows were not regenerated.",
        "  - Fixed-length style was not recomputed because the Kevin checkout is absent.",
        "",
    ]
    (EXP / "manifest.yaml").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    plan = preflight()
    if args.preflight_only:
        return
    generate_adapter_arms(plan)
    generate_prompt_arm(plan)
    score_meta = score_new()
    result = compare(score_meta)
    write_reports(result, plan)
    write_manifest_yaml(score_meta)
    (EXP / "raw" / "COMPLETE").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
