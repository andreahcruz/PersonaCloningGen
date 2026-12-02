"""Capture the five currently deployed app methods on frozen questions.

The runner stores every response/error and computes only observable measures.
This is not Kevin's historical five-arm panel: Relabel+dense RAG is absent
from the current app, and ontology is an added arm. Correctness/faithfulness
require a separate, provisional scoring experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml


METHODS = ("baseline", "personarag", "qlora", "model_f", "ontology_rag")


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median_or_none(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def outcome(request: dict, response: dict | None, error: str | None, elapsed: float) -> dict:
    status = response.get("status") if response else "error"
    checks = response.get("checks") or {} if response else {}
    return {"question_id": request["question_id"], "method": request["method"],
            "request": request["payload"], "response": response,
            "error": error, "elapsed_seconds": round(elapsed, 3),
            "completed": bool(response and status == "complete" and response.get("draft")),
            "format_pass": checks.get("format_compliance", {}).get("status") == "pass" if response else False,
            "completion_pass": checks.get("completion", {}).get("status") == "pass" if response else False,
            "refused": bool(response and status == "insufficient_evidence"),
            "response_status": status,
            "input_tokens": (response.get("usage") or {}).get("input_tokens") if response else None,
            "output_tokens": (response.get("usage") or {}).get("output_tokens") if response else None,
            "quality_screen": response.get("quality_screen") if response else None}


def summarize(rows: list[dict], questions: list[dict], hourly_rate: float | None = None) -> dict:
    by_id = {row["id"]: row for row in questions}
    expected = {(question["id"], method) for question in questions for method in METHODS}
    actual = {(row["question_id"], row["method"]) for row in rows}
    if len(actual) != len(rows) or actual != expected:
        raise ValueError("Comparison is incomplete or contains duplicate question/method outcomes")
    supported_ids = {q["id"] for q in questions if q.get("ontology_coverage") == "sufficient"}

    def groups_for(selected_ids: set[str]) -> dict:
      groups = {}
      for method in METHODS:
        selected = [row for row in rows if row["method"] == method and row["question_id"] in selected_ids]
        if not selected:
            groups[method] = None
            continue
        durations = [row["elapsed_seconds"] for row in selected]
        answerable = [row for row in selected if by_id[row["question_id"]]["answerability"] == "answerable"]
        unanswerable = [row for row in selected if by_id[row["question_id"]]["answerability"] == "unanswerable"]
        groups[method] = {
            "requests": len(selected), "completed": sum(row["completed"] for row in selected),
            "format_passes": sum(row.get("format_pass", False) for row in selected),
            "completion_passes": sum(row.get("completion_pass", False) for row in selected),
            "failed_requests": sum(row["response_status"] == "error" for row in selected),
            "withheld_by_quality_screen": sum(row["response_status"] == "validation_failed" for row in selected),
            "coverage_all": round(sum(row["completed"] for row in selected) / len(selected), 4),
            "refusal_rate_all": round(sum(row["refused"] for row in selected) / len(selected), 4),
            "coverage_answerable": round(sum(row["completed"] for row in answerable) / len(answerable), 4) if answerable else None,
            "appropriate_refusals": sum(row["refused"] for row in unanswerable),
            "false_refusals": sum(row["refused"] for row in answerable),
            "unanswerable_questions": len(unanswerable), "answerable_questions": len(answerable),
            "median_latency_seconds": median_or_none(durations),
            "estimated_compute_cost_usd": None if hourly_rate is None else round(sum(durations) * hourly_rate / 3600, 6),
            "input_tokens": sum(row["input_tokens"] for row in selected if isinstance(row.get("input_tokens"), int)) or None,
            "output_tokens": sum(row["output_tokens"] for row in selected if isinstance(row.get("output_tokens"), int)) or None,
            "correctness": None, "source_faithfulness": None,
            "citation_accuracy": None, "unsupported_claim_rate": None,
            "quality_status": "not_adjudicated",
        }
      return groups
    groups = groups_for(set(by_id))
    reviewed = all(q.get("reference_review", {}).get("status") == "approved" for q in questions)
    return {"version": "deployed-app-five-method-comparison.v2",
            "panel": "deployed_app_five; historical_relabel_dense_arm_absent",
            "reference_status": "reviewed" if reviewed else "provisional_unreviewed",
            "question_count": len(questions), "rows": len(rows), "methods": groups,
            "ontology_supported_subset": {"question_ids": sorted(supported_ids), "question_count": len(supported_ids),
                                          "methods": groups_for(supported_ids)},
            "unknown_answerability_questions": sum(q["answerability"] not in {"answerable", "unanswerable"} for q in questions),
            "hourly_rate_usd": hourly_rate,
            "cost_method": None if hourly_rate is None else "sum of serialized API wall times multiplied by supplied hourly EC2 rate; shared idle costs excluded",
            "limitations": ["Correctness and faithfulness require separately recorded adjudication; they are not inferred from generation success.",
                            "Questions overlap retrieval/training sources; query-level holdout only.",
                            "Model token counts are unavailable through the current unified API and remain null."]}


def run(base_url: str, dataset: Path, out: Path, hourly_rate: float | None, *,
        resume: bool = False, release_contract: Path | None = None):
    if out.exists() and not resume:
        raise ValueError("Refusing to overwrite a comparison run")
    prepared = json.loads(dataset.read_text())
    questions = prepared["questions"]
    if len(questions) not in {24, 30} or len({row["id"] for row in questions}) != len(questions):
        raise ValueError("Expected 24 development or 30 gold questions")
    release_sha256 = hash_file(release_contract) if release_contract else None
    if resume and out.exists():
        manifest = json.loads((out / "manifest.json").read_text())
        if (manifest.get("dataset_sha256") != hash_file(dataset) or manifest.get("base_url") != base_url
                or tuple(manifest.get("methods", [])) != METHODS or manifest.get("hourly_rate_usd") != hourly_rate
                or manifest.get("release_contract_sha256") != release_sha256):
            raise ValueError("Cannot resume a comparison with changed input, endpoint, or cost assumptions")
    else:
        out.mkdir(parents=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        manifest = {
            "experiment_id": out.name, "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_sha256": hash_file(dataset), "base_url": base_url,
            "methods": METHODS, "execution": "sequential, one request per question/method",
            "reference_status": "reviewed" if all(q.get("reference_review", {}).get("status") == "approved" for q in questions) else "provisional_unreviewed",
            "hourly_rate_usd": hourly_rate, "release_contract_sha256": release_sha256,
            "git": {"commit": commit, "dirty": dirty}, "hardware": platform.platform(),
            "python_version": sys.version,
            "warnings": ["Reference prose is unadjudicated; generation success is not correctness.",
                         "This app panel omits Kevin's historical Relabel+dense RAG arm; ontology is an added research arm.",
                         "Generation paths use different writers, so this is not a retrieval-only ablation."],
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        experiment_manifest = {
            "experiment_id": out.name, "timestamp": manifest["created_at"],
            "execution_commands": sys.argv, "git": manifest["git"],
            "data": {"source_manifest": str(dataset), "source_hashes": {},
                     "processed_dataset_hash": hash_file(dataset), "split_manifest_hash": "recorded in frozen question set",
                     "gold_eval_hash": hash_file(dataset)},
            "rag": {"persona_profile_hash": "record on deployment", "chroma_collection": "record on deployment",
                    "index_version_or_snapshot": release_sha256 or "not supplied",
                    "embedding_model": "record on deployment"},
            "model": {"model_name": "five API methods", "model_or_adapter_hash": "record on deployment",
                      "config": "identical brief per question; method-specific frozen generation", "random_seed": "method-specific"},
            "evaluation": {"evaluator_commit": commit, "judge_model": "n/a: observable outcomes only",
                           "judge_config": "separate provisional scoring experiment"},
            "environment": {"python_version": sys.version, "package_snapshot": "isolated ontology environment",
                            "hardware": platform.platform()},
            "outputs": {"raw": "raw/", "metrics": "summary.json", "warnings_and_failures": "raw/"},
        }
        (out / "manifest.yaml").write_text(yaml.safe_dump(experiment_manifest, sort_keys=False))
    rows = []
    for question in questions:
        for method in METHODS:
            existing = out / "raw" / f"{question['id']}-{method}.json"
            if existing.exists():
                prior = json.loads(existing.read_text())
                if prior.get("question_id") != question["id"] or prior.get("method") != method:
                    raise ValueError("Existing comparison row has a mismatched identity")
                rows.append(prior)
                continue
            payload = {"method": method, "format": question["format"], "topic": question["topic"],
                       "audience": question.get("audience", "B2B SaaS founders"),
                       "goal": question.get("goal", "Answer the topic using available evidence"),
                       "cta": question.get("cta", "none"), "k": question.get("k", 4)}
            request = {"question_id": question["id"], "method": method, "payload": payload}
            started = time.perf_counter()
            response = None
            error = None
            try:
                message = Request(base_url.rstrip("/") + "/generate", data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(message, timeout=650) as result:
                    response = json.loads(result.read())
            except HTTPError as failure:
                error = f"HTTP {failure.code}: {failure.read(2000).decode(errors='replace')}"
            except (URLError, TimeoutError, ValueError, OSError) as failure:
                error = str(failure)
            row = outcome(request, response, error, time.perf_counter() - started)
            rows.append(row)
            existing.parent.mkdir(parents=True, exist_ok=True)
            with existing.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps({"question": question["id"], "method": method, "status": row["response_status"]}), flush=True)
    report = summarize(rows, questions, hourly_rate)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hourly-rate-usd", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--release-contract", type=Path)
    args = parser.parse_args()
    if args.hourly_rate_usd is not None and args.hourly_rate_usd < 0:
        parser.error("Hourly rate must be nonnegative")
    print(json.dumps(run(args.base_url, args.dataset, args.out, args.hourly_rate_usd,
                         resume=args.resume, release_contract=args.release_contract), indent=2))
