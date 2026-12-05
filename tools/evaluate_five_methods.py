"""Capture comparable five-method API outcomes for frozen questions.

The runner stores every response/error and computes only observable measures.
Correctness and faithfulness need separate human annotations; pending reference
answers cannot become final scores through this tool.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


METHODS = ("baseline", "personarag", "qlora", "model_f", "ontology_rag")


def request_payload(question: dict, method: str) -> dict:
    """Use one shared brief; reference answers and rubric facts stay scoring-only."""
    if method not in METHODS:
        raise ValueError("Unknown comparison method")
    return {"method": method, "format": question["format"], "topic": question["topic"],
            "audience": question.get("audience", "B2B SaaS founders"),
            "goal": question.get("goal", "Answer the topic using available evidence"),
            "cta": question.get("cta", "none"), "k": question.get("k", 4)}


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
            "input_tokens": None, "output_tokens": None}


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
            "completed_with_observable_checks": sum(
                row["completed"] and row.get("format_pass", False) and row.get("completion_pass", False)
                for row in selected),
            "format_passes": sum(row.get("format_pass", False) for row in selected),
            "completion_passes": sum(row.get("completion_pass", False) for row in selected),
            "failed_requests": sum(row["response_status"] == "error" for row in selected),
            "coverage_all": round(sum(row["completed"] for row in selected) / len(selected), 4),
            "checked_completion_rate_all": round(sum(
                row["completed"] and row.get("format_pass", False) and row.get("completion_pass", False)
                for row in selected) / len(selected), 4),
            "refusal_rate_all": round(sum(row["refused"] for row in selected) / len(selected), 4),
            "coverage_answerable": round(sum(row["completed"] for row in answerable) / len(answerable), 4) if answerable else None,
            "appropriate_refusals": sum(row["refused"] for row in unanswerable),
            "false_refusals": sum(row["refused"] for row in answerable),
            "unanswerable_questions": len(unanswerable), "answerable_questions": len(answerable),
            "median_latency_seconds": median_or_none(durations),
            "estimated_compute_cost_usd": None if hourly_rate is None else round(sum(durations) * hourly_rate / 3600, 6),
            "input_tokens": None, "output_tokens": None,
            "correctness": None, "source_faithfulness": None,
            "citation_accuracy": None, "unsupported_claim_rate": None,
            "quality_status": "not_adjudicated",
        }
      return groups
    groups = groups_for(set(by_id))
    reviewed = all(q.get("reference_review", {}).get("status") == "approved" for q in questions)
    return {"version": "five-method-comparison.v1", "reference_status": "reviewed" if reviewed else "provisional_unreviewed",
            "question_count": len(questions), "rows": len(rows), "methods": groups,
            "ontology_supported_subset": {"question_ids": sorted(supported_ids), "question_count": len(supported_ids),
                                          "methods": groups_for(supported_ids)},
            "unknown_answerability_questions": sum(q["answerability"] not in {"answerable", "unanswerable"} for q in questions),
            "hourly_rate_usd": hourly_rate,
            "cost_method": None if hourly_rate is None else "sum of serialized API wall times multiplied by supplied hourly EC2 rate; shared idle costs excluded",
            "limitations": ["Observable format/completion checks are not correctness or evidence-support judgments.",
                            "Correctness and faithfulness require separately recorded adjudication; they are not inferred from generation success.",
                            "Questions overlap retrieval/training sources; query-level holdout only.",
                            "Model token counts are unavailable through the current unified API and remain null."]}


def run(base_url: str, dataset: Path, out: Path, hourly_rate: float | None, *, resume: bool = False):
    if out.exists() and not resume:
        raise ValueError("Refusing to overwrite a comparison run")
    prepared = json.loads(dataset.read_text())
    questions = prepared["questions"]
    if len(questions) not in {24, 30} or len({row["id"] for row in questions}) != len(questions):
        raise ValueError("Expected 24 development or 30 gold questions")
    if resume and out.exists():
        manifest = json.loads((out / "manifest.json").read_text())
        if (manifest.get("dataset_sha256") != hash_file(dataset) or manifest.get("base_url") != base_url
                or tuple(manifest.get("methods", [])) != METHODS or manifest.get("hourly_rate_usd") != hourly_rate):
            raise ValueError("Cannot resume a comparison with changed input, endpoint, or cost assumptions")
    else:
        out.mkdir(parents=True)
        (out / "manifest.json").write_text(json.dumps({
            "experiment_id": out.name, "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_sha256": hash_file(dataset), "base_url": base_url,
            "methods": METHODS, "execution": "sequential, one request per question/method",
            "reference_status": "reviewed" if all(q.get("reference_review", {}).get("status") == "approved" for q in questions) else "provisional_unreviewed",
            "hourly_rate_usd": hourly_rate}, indent=2) + "\n")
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
            payload = request_payload(question, method)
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
    args = parser.parse_args()
    if args.hourly_rate_usd is not None and args.hourly_rate_usd < 0:
        parser.error("Hourly rate must be nonnegative")
    print(json.dumps(run(args.base_url, args.dataset, args.out, args.hourly_rate_usd, resume=args.resume), indent=2))
