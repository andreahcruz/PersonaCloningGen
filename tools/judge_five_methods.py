"""Provisional, fixed local-model review of a completed five-method comparison.

The gold reference is scoring data only; this tool never generates drafts.
Raw judgments and failures are retained. It cannot establish human-verified
correctness or source truth, and refusals never receive perfect scores.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time

import requests


MODEL = "mistral:latest"
PROMPT = """Judge a generated response against the supplied reference rubric and
visible source cards. Gold references are rubric targets, not source evidence.
Never infer that a plausible statement is source-supported. Treat missing
references, partial snippets, and ambiguous attribution as uncertain. Rate
reference correctness from 0 (contradicts or irrelevant) to 4 (all supplied
rubric facts addressed); this is provisional, not a human score. List concrete
draft assertions unsupported by the visible source text. Source faithfulness
and source-card alignment must be not_applicable if no sources were supplied.
If sources were supplied, use supported, unsupported, or uncertain for each.
Do not award perfect faithfulness to an empty or refused response. Return only
the required JSON schema, with concise reasons."""
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "reference_correctness": {"type": "integer", "minimum": 0, "maximum": 4},
        "source_faithfulness": {"type": "string", "enum": ["supported", "unsupported", "uncertain", "not_applicable"]},
        "source_card_alignment": {"type": "string", "enum": ["accurate", "inaccurate", "uncertain", "not_applicable"]},
        "unsupported_assertions": {"type": "array", "items": {"type": "string"}},
        "missing_reference_facts": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["reference_correctness", "source_faithfulness", "source_card_alignment",
                 "unsupported_assertions", "missing_reference_facts", "reason"],
}
METHODS = ("baseline", "personarag", "qlora", "model_f", "ontology_rag")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_judgment(value: dict, has_sources: bool) -> dict:
    if (not isinstance(value, dict) or set(value) != set(SCHEMA["required"])
            or type(value["reference_correctness"]) is not int
            or not 0 <= value["reference_correctness"] <= 4
            or value["source_faithfulness"] not in SCHEMA["properties"]["source_faithfulness"]["enum"]
            or value["source_card_alignment"] not in SCHEMA["properties"]["source_card_alignment"]["enum"]
            or not all(isinstance(value[key], list) and all(isinstance(item, str) for item in value[key])
                       for key in ("unsupported_assertions", "missing_reference_facts"))
            or not isinstance(value["reason"], str) or not value["reason"].strip()):
        raise ValueError("Judge returned an invalid schema")
    if not has_sources and (value["source_faithfulness"] != "not_applicable"
                            or value["source_card_alignment"] != "not_applicable"):
        raise ValueError("Source judgments cannot be assigned without source cards")
    if has_sources and (value["source_faithfulness"] == "not_applicable"
                        or value["source_card_alignment"] == "not_applicable"):
        raise ValueError("Source judgments were omitted for a sourced response")
    return value


def judge_row(question: dict, response: dict, *, base_url: str, timeout: float) -> dict:
    sources = response.get("sources") or []
    visible_sources = [{"url": row.get("url"), "text": row.get("text"),
                        "claim": row.get("claim")} for row in sources[:8]]
    request = {
        "model": MODEL, "stream": False, "format": SCHEMA,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 768},
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps({
                "topic": question["topic"], "format": question["format"],
                "expected_facts": question["reference_review"]["expected_facts"],
                "rubric_must_haves": question["reference_review"].get("rubric_must_haves", []),
                "gold_reference": question["reference_review"]["answer"],
                "draft": response["draft"], "visible_source_cards": visible_sources,
            }, ensure_ascii=False)},
        ],
    }
    result = requests.post(base_url.rstrip("/") + "/api/chat", json=request, timeout=timeout)
    result.raise_for_status()
    body = result.json()
    if not body.get("done") or body.get("done_reason") == "length":
        raise ValueError("Judge response was incomplete")
    return {"judgment": validate_judgment(json.loads(body["message"]["content"]), bool(sources)),
            "raw": body}


def summarize(rows: list[dict], questions: list[dict]) -> dict:
    expected = {(question["id"], method) for question in questions for method in METHODS}
    if {(row["question_id"], row["method"]) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate comparison cells")
    supported = {question["id"] for question in questions if question.get("ontology_coverage") == "sufficient"}

    def groups(selected_ids: set[str]) -> dict:
        result = {}
        for method in METHODS:
            items = [row for row in rows if row["method"] == method and row["question_id"] in selected_ids]
            graded = [row["judgment"] for row in items if row.get("judgment")]
            sourced = [value for value in graded if value["source_faithfulness"] != "not_applicable"]
            result[method] = {
                "questions": len(items), "completed_and_graded": len(graded),
                "refused": sum(row["status"] == "insufficient_evidence" for row in items),
                "withheld": sum(row["status"] == "draft_withheld" for row in items),
                "errors_or_timeouts": sum(row["status"] == "error" for row in items),
                "judge_failures": sum(row["judge_status"] == "error" for row in items),
                "provisional_mean_correctness_0_to_4": (
                    round(statistics.mean(value["reference_correctness"] for value in graded), 3) if graded else None),
                "source_judgment_denominator": len(sourced),
                "provisional_supported_source_responses": sum(value["source_faithfulness"] == "supported" for value in sourced),
                "provisional_source_faithfulness_rate": (
                    round(sum(value["source_faithfulness"] == "supported" for value in sourced) / len(sourced), 4)
                    if sourced else None),
                "provisional_accurate_source_cards": sum(value["source_card_alignment"] == "accurate" for value in sourced),
                "provisional_source_card_alignment_rate": (
                    round(sum(value["source_card_alignment"] == "accurate" for value in sourced) / len(sourced), 4)
                    if sourced else None),
                "flagged_unsupported_assertions": sum(len(value["unsupported_assertions"]) for value in graded),
                "provisional_unsupported_response_rate": (
                    round(sum(bool(value["unsupported_assertions"]) for value in graded) / len(graded), 4)
                    if graded else None),
            }
        return result

    return {"version": "five-method-provisional-judge.v1", "quality_status": "automated_provisional_not_human_verified",
            "all_questions": groups({q["id"] for q in questions}),
            "ontology_supported_subset": {"question_ids": sorted(supported), "methods": groups(supported)},
            "limitations": ["Reference prose and source snippets are not independently evidence-adjudicated.",
                            "Only completed drafts are graded; refusals, withheld drafts, and errors stay in coverage denominators.",
                            "Source-card alignment is a citation proxy; the app does not require inline citations.",
                            "A local language-model judge can be wrong or favor particular writing styles."]}


def run(comparison: Path, dataset: Path, out: Path, *, base_url: str, timeout: float, resume: bool) -> dict:
    if out.exists() and not resume:
        raise ValueError("Refusing to overwrite a judgment run")
    questions = json.loads(dataset.read_text(encoding="utf-8"))["questions"]
    if len(questions) != 30:
        raise ValueError("Expected unchanged 30-topic gold comparison")
    manifest = json.loads((comparison / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset_sha256"] != sha(dataset):
        raise ValueError("Comparison and rubric dataset differ")
    cells = {}
    for path in (comparison / "raw").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        key = (row["question_id"], row["method"])
        if key in cells:
            raise ValueError("Duplicate comparison cell")
        cells[key] = row
    expected = {(q["id"], method) for q in questions for method in METHODS}
    if set(cells) != expected:
        raise ValueError("Five-method comparison has missing or extra cells")
    response = requests.get(base_url.rstrip("/") + "/api/tags", timeout=30)
    response.raise_for_status()
    identities = [row["digest"] for row in response.json().get("models", []) if row.get("name") == MODEL]
    if len(identities) != 1:
        raise ValueError("Judge model digest is unavailable or ambiguous")
    model_digest = identities[0]
    out.mkdir(parents=True, exist_ok=resume)
    record = {"version": "five-method-provisional-judge.v1", "created_at": datetime.now(timezone.utc).isoformat(),
              "comparison_manifest_sha256": sha(comparison / "manifest.json"), "dataset_sha256": sha(dataset),
              "model": MODEL, "model_digest": model_digest, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
              "schema_sha256": hashlib.sha256(json.dumps(SCHEMA, sort_keys=True).encode()).hexdigest(),
              "settings": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 768}}
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != record:
        prior = json.loads(manifest_path.read_text())
        if {k: v for k, v in prior.items() if k != "created_at"} != {k: v for k, v in record.items() if k != "created_at"}:
            raise ValueError("Cannot resume judgment with changed model, prompt, dataset, or comparison")
    elif not manifest_path.exists():
        manifest_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    rows = []
    for question in questions:
        for method in METHODS:
            cell = cells[(question["id"], method)]
            path = out / "raw" / f"{question['id']}-{method}.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            result = {"question_id": question["id"], "method": method,
                      "status": cell["response_status"], "judgment": None,
                      "judge_status": "not_scored", "error": None}
            draft = (cell.get("response") or {}).get("draft")
            if cell.get("completed") and draft:
                started = time.perf_counter()
                try:
                    judged = judge_row(question, cell["response"], base_url=base_url, timeout=timeout)
                    result.update(judged)
                    result["judge_status"] = "complete"
                except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                    result.update({"judge_status": "error", "error": str(error)})
                result["seconds"] = round(time.perf_counter() - started, 3)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            rows.append(result)
            print(json.dumps({"question": question["id"], "method": method,
                              "judge_status": result["judge_status"]}), flush=True)
    report = summarize(rows, questions)
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.comparison, args.dataset, args.out, base_url=args.ollama,
                         timeout=args.timeout, resume=args.resume), indent=2))
