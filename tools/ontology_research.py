#!/usr/bin/env python3
"""Prepare, extract, verify and calibrate a bounded offline ontology pilot."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.ontology_contract import snapshot_from_dict, validate_snapshot
from research.ontology_validation import (
    SpanExtraction, EXTRACT_PROMPT, Proposal, RecordedModel, Settings, VERSION,
    calibration_report, digest, programmatic_checks, verify_claim, windows, source_spans, expand_span_proposal,
)


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def register(directory: Path, command: list[str], inputs: dict):
    if directory.exists():
        manifest = read(directory / "manifest.json")
        if manifest["inputs"] != inputs:
            raise ValueError("Changed input/configuration needs a new experiment directory")
        return
    directory.mkdir(parents=True)
    write_new(directory / "manifest.json", {
        "experiment_id": directory.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "execution_commands": [command], "git": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "dirty": True},
        "inputs": inputs, "model": asdict(Settings()),
        "code_hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ("research/ontology_validation.py", "tools/ontology_research.py", "backend/ontology_contract.py")},
        "evaluation": {"kind": "automatic claim verification; human calibration required"},
        "environment": {"python": sys.version, "hardware": platform.platform()},
        "outputs": {"raw": "model-responses/", "metrics": "summary.json", "warnings_and_failures": "results/"},
    })


def prepare(questions_path: Path, corpus_path: Path, chroma_path: Path, publication_path: Path, out: Path):
    questions = [json.loads(line) for line in questions_path.read_text().splitlines() if line.strip()]
    if len(questions) != 24:
        raise ValueError("Expected Kevin's frozen 24-question development set")
    rows = [json.loads(line) for line in corpus_path.read_text().splitlines() if line.strip()]
    publication = read(publication_path)
    bundle = publication["bundle"]
    snapshot = snapshot_from_dict(bundle["snapshot"])
    validated = validate_snapshot(snapshot, bundle["bodies"], bundle["proofs"])
    admitted = {row.record_id for row in validated.documents if row.retrievable}
    by_url = {row.source_url: row for row in snapshot.documents if row.id in admitted}
    connection = sqlite3.connect(f"file:{chroma_path.resolve()}?mode=ro", uri=True)
    sources = []
    try:
        for question in questions:
            record = rows[question["source_line"] - 1]
            body = record["content"]
            body_hash = hashlib.sha256(body.encode()).hexdigest()
            if body_hash != question["source_output_sha256"] or record["url"] != question["source_url"]:
                raise ValueError(f"Frozen development source mismatch: {question['id']}")
            row_id = f"train_{question['source_row_id']}"
            fields = connection.execute(
                "SELECT m.key,m.string_value,m.int_value FROM embeddings e JOIN embedding_metadata m ON m.id=e.id WHERE e.embedding_id=?",
                [row_id],
            ).fetchall()
            metadata = {key: text if text is not None else number for key, text, number in fields}
            if metadata.get("split") != "train" or metadata.get("group_id") != question["group_id"]:
                raise ValueError(f"Index/train membership mismatch: {row_id}")
            document = by_url.get(record["url"])
            sources.append({
                "source_id": document.id if document else "source:" + digest({"url": record["url"], "body": body_hash}),
                "url": record["url"], "title": record["title"], "body": body, "body_sha256": body_hash,
                "date": record.get("date"), "split": "train", "group_id": question["group_id"],
                "chroma_ids": [row_id], "source_line": question["source_line"],
                "topic_area": question["topic_area"], "development_question_id": question["id"],
                "author_status": "human_admitted" if document else "needs_source_review",
                "source_caveat": "Frozen-source admission retained; Source 2 live-page mismatch remains recorded." if document else "Kevin development locator is not a new authorship attestation.",
            })
    finally:
        connection.close()
    sources.sort(key=lambda row: (row["author_status"] != "human_admitted", row["development_question_id"]))
    register(out, sys.argv, {"questions_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
                           "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(), "publication_sha256": hashlib.sha256(publication_path.read_bytes()).hexdigest()})
    write_new(out / "sources.json", sources)
    write_new(out / "development-questions.json", questions)
    # Keep old wording AND structured actions. Previous rejections are usable
    # calibration labels; pending/quarantined records do not become invented gold.
    documents = {row.id: row for row in snapshot.documents}
    supports = {row.id: row for row in snapshot.supports}
    spans = {row.id: row for row in snapshot.spans}
    passages = {row.id: row for row in snapshot.passages}
    entities = {row.id: row for row in snapshot.entities}
    cases = []
    for assertion in snapshot.assertions:
        if assertion.lifecycle.value not in {"reviewed", "rejected"} or assertion.review is None:
            continue
        support = supports[assertion.support_id]
        bound = [spans[entry.span_id] for entry in support.evidence]
        document_id = passages[bound[0].passage_id].document_id
        source = next(row for row in sources if row["url"] == documents[document_id].source_url)
        # Include the full enclosing evidence interval, preserving intervening
        # qualifications rather than assembling a quote from disconnected text.
        quote = source["body"][min(row.start for row in bound):max(row.end for row in bound)]
        statement = assertion.statement
        proposal = Proposal(
            text=assertion.text, subject=entities[statement.subject_id].canonical_name,
            speaker=entities[statement.speaker_id].canonical_name, predicate=statement.predicate.value,
            object=entities[statement.object_id].canonical_name if statement.object_id else "metric observation",
            quote=quote, conditions=[], time=None, quantities=[],
            legacy_structure={"statement": asdict(statement), "entity_names": {key: value.canonical_name for key, value in entities.items()}},
        )
        cases.append({"case_id": assertion.id, "source_id": source["source_id"], "claim": proposal.model_dump(),
                      "human_label": "accept" if assertion.lifecycle.value == "reviewed" else "reject",
                      "reviewer": assertion.review.reviewer, "review_reference": assertion.review.reference,
                      "label_scope": "historical human decision; calibration only, never held-out evaluation"})
    write_new(out / "calibration-cases.json", cases)
    write_new(out / "summary.json", {"sources": len(sources), "human_admitted_sources": sum(row["author_status"] == "human_admitted" for row in sources),
                                     "historical_calibration_cases": len(cases), "model_calls": 0})
    export_review(out)


def register_admitted(admission_directory: Path, calibration_cases: Path, out: Path):
    """Create a new extraction run from the separately reviewed source-admission artifact.

    Source admission is rechecked here, but it never implies claim approval.
    The input artifacts are copied into a new experiment so later source edits
    cannot silently change the run.
    """
    source_path = admission_directory / "sources.json"
    verification_path = admission_directory / "source-admission-verification.json"
    sources = read(source_path)
    verification = read(verification_path)
    if (verification.get("source_count") != 24 or verification.get("newly_admitted") != 19
            or verification.get("previously_admitted_preserved") != 5
            or verification.get("claim_approvals_granted") != 0
            or verification.get("chrome_contamination_found") != 0
            or verification.get("exact_chroma_text_matches") != 19
            or verification.get("frozen_hash_matches") != 19
            or verification.get("train_split_group_matches") != 19):
        raise ValueError("Source-admission verification is incomplete or no longer matches the reviewed gate")
    if len(sources) != 24 or len({row.get("url") for row in sources}) != 24:
        raise ValueError("Expected exactly 24 unique, admitted frozen source records")
    if any(row.get("author_status") != "human_admitted" or row.get("split") != "train" for row in sources):
        raise ValueError("Every extraction source must be explicitly admitted and train-only")
    by_chroma = {row.get("chroma_id"): row for row in verification.get("sources", [])}
    if len(by_chroma) != 19:
        raise ValueError("Admission evidence must cover all 19 newly admitted Chroma rows")
    for source in sources:
        body = source.get("body", "")
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != source.get("body_sha256"):
            raise ValueError(f"Frozen source body hash mismatch: {source.get('url')}")
        for row_id in source.get("chroma_ids", []):
            record = by_chroma.get(row_id)
            if record is not None:
                if (record.get("url") != source.get("url") or record.get("frozen_sha256") != source.get("body_sha256")
                        or not record.get("exact_chroma_text_match") or not record.get("train_split_group_match")
                        or record.get("claim_human_approval") is not False):
                    raise ValueError(f"Newly admitted source no longer matches its Chroma evidence: {row_id}")
                source["candidate_extraction_notes"] = list(record.get("notes", []))
            elif not row_id.startswith("train_"):
                raise ValueError(f"Source is missing a verified train Chroma row: {row_id}")
    cases = read(calibration_cases)
    if not cases or any(case.get("human_label") not in {"accept", "reject", "unsure"} for case in cases):
        raise ValueError("Expected explicit historical human-reviewed calibration cases")
    inputs = {
        "source_admission_experiment": admission_directory.name,
        "source_admission_sha256": hashlib.sha256(verification_path.read_bytes()).hexdigest(),
        "source_catalog_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "source_count": len(sources),
        "source_ids_sha256": digest(sorted((row["source_id"], row["body_sha256"], row["chroma_ids"]) for row in sources)),
        "calibration_cases_sha256": hashlib.sha256(calibration_cases.read_bytes()).hexdigest(),
        "claim_approvals_granted": 0,
        "model_settings": asdict(Settings()),
    }
    register(out, sys.argv, inputs)
    write_new(out / "sources.json", sources)
    write_new(out / "calibration-cases.json", cases)
    write_new(out / "summary.json", {
        "source_count": len(sources), "source_admission_count": verification["newly_admitted"],
        "previously_admitted_preserved": verification["previously_admitted_preserved"],
        "eligible_claims_at_registration": 0, "human_claim_approvals_granted": 0,
        "calibration_cases": len(cases), "model_calls": 0,
        "status": "registered; extraction not yet run",
    })
    export_review(out)


def export_review(directory: Path):
    sources = {row["source_id"]: row for row in read(directory / "sources.json")}
    rows = []
    for path in sorted((directory / "results").glob("*.json")):
        result = read(path)
        if "claim" not in result:
            continue
        source = sources[result["source_id"]]
        rows.append(f"<section><h2>{html.escape(result['claim']['text'])}</h2><p>{html.escape(source['title'])}</p>"
                    f"<blockquote>{html.escape(result['claim']['quote'])}</blockquote>"
                    f"<p>Automatic status: {html.escape(result['decision'])}</p><p>{html.escape(str(result.get('semantic',{}).get('reason','Programmatic checks require review')))}</p>"
                    f"<p>Case ID: {html.escape(result['claim_id'])}</p><details><summary>Structured fields and checks</summary><pre>{html.escape(json.dumps(result,indent=2))}</pre></details></section>")
    admission = "".join(f"<li>{html.escape(source['title'])} — {source['author_status']} — <a href='{html.escape(source['url'],quote=True)}'>source</a></li>" for source in sources.values())
    body = "<!doctype html><meta charset='utf-8'><title>Ontology research review</title><style>body{max-width:900px;margin:40px auto;font:17px system-ui;line-height:1.6}section{border:1px solid #ccd;padding:20px;margin:20px 0}blockquote{background:#eef;padding:15px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
    body += "<h1>Research calibration and uncertainty queue</h1><p>Automatic candidates have no human approval. Review a small calibration sample and uncertain cases; never rubber-stamp all outputs.</p><details><summary>Source admission status</summary><ul>" + admission + "</ul></details>" + "".join(rows)
    (directory / "review.html").write_text(body)


def rescreen_saved(run_directory: Path, out: Path):
    """Apply current deterministic guards to recorded claims without model calls.

    A previous review-required result cannot be promoted solely by changing
    programmatic rules. The existing semantic verdict and its applicability
    must also remain present before an old pass can retain candidate status.
    """
    if out.exists():
        raise ValueError("Refusing to overwrite a recorded rescreen experiment")
    source_path = run_directory / "sources.json"
    sources = {row["source_id"]: row for row in read(source_path)}
    prior_paths = sorted((run_directory / "results").glob("*.json"))
    if not sources or not prior_paths:
        raise ValueError("A frozen source catalog and saved claim results are required")
    records = []
    for path in prior_paths:
        prior = read(path)
        if "claim" not in prior:
            continue
        source = sources[prior["source_id"]]
        if hashlib.sha256(source["body"].encode()).hexdigest() != source["body_sha256"]:
            raise ValueError(f"Mutated source body: {source['source_id']}")
        claim = Proposal.model_validate(prior["claim"])
        if prior["claim_id"] != digest({"source": source["source_id"], "body": source["body_sha256"], "claim": claim.model_dump()}):
            raise ValueError(f"Mutated saved claim: {path.name}")
        checks = programmatic_checks(source, claim)
        decision = "review_required"
        if prior["decision"] == "automatic_pass_candidate" and checks["passed"]:
            semantic = prior.get("semantic", {})
            applicable = prior.get("semantic_applicability", {})
            active = [name for name, active in applicable.items() if active]
            if active and all(semantic.get(name) == "supported" for name in active) and not semantic.get("missing_qualifications"):
                decision = "automatic_pass_candidate"
        record = {**prior, "version": VERSION, "previous_version": prior["version"],
                  "previous_decision": prior["decision"], "programmatic": checks,
                  "decision": decision, "rescreen_only": True,
                  "human_approved": False, "runtime_eligible": False}
        records.append(record)
    if not records:
        raise ValueError("No saved claims were found")
    write_new(out / "manifest.json", {
        "experiment_id": out.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "kind": "deterministic replay of saved extraction results; zero model calls",
        "source_experiment": run_directory.name,
        "source_catalog_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "saved_results_sha256": digest([(path.name, hashlib.sha256(path.read_bytes()).hexdigest()) for path in prior_paths]),
        "validator_version": VERSION,
        "validator_sha256": hashlib.sha256((ROOT / "research/ontology_validation.py").read_bytes()).hexdigest(),
    })
    write_new(out / "sources.json", list(sources.values()))
    for record in records:
        write_new(out / "results" / (record["claim_id"] + ".json"), record)
    summary = {
        "claims": len(records), "model_calls": 0,
        "previous_candidates": sum(row["previous_decision"] == "automatic_pass_candidate" for row in records),
        "current_candidates": sum(row["decision"] == "automatic_pass_candidate" for row in records),
        "sent_to_review": sum(row["decision"] == "review_required" for row in records),
        "demoted_claim_ids": sorted(row["claim_id"] for row in records if row["previous_decision"] == "automatic_pass_candidate" and row["decision"] != "automatic_pass_candidate"),
        "runtime_eligible": 0,
        "limitation": "Programmatic replay does not independently verify semantic accuracy; separate human calibration is required.",
    }
    write_new(out / "summary.json", summary)
    export_review(out)
    print(json.dumps(summary, indent=2))


def run(directory: Path, mode: str, max_sources: int, cases_path: Path | None = None):
    manifest = read(directory / "manifest.json")
    if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected for name, expected in manifest["code_hashes"].items()):
        raise ValueError("Implementation changed since registration; start a new experiment")
    sources = read(directory / "sources.json")
    model = RecordedModel(directory / "model-responses")
    model.verify_identity()
    results_dir = directory / "results"
    results_dir.mkdir(exist_ok=True)
    failures = []
    if mode == "calibrate":
        selected_cases = cases_path or directory / "calibration-cases.json"
        cases = read(selected_cases)
        results = []
        for case in cases:
            source = next(row for row in sources if row["source_id"] == case["source_id"])
            try:
                result = verify_claim(source, Proposal.model_validate(case["claim"]), model)
                result["case_id"] = case["case_id"]
                results.append(result)
                path = results_dir / f"calibration-{digest(case)}.json"
                if not path.exists():
                    write_new(path, result)
            except ValueError as error:
                failures.append({"case_id": case["case_id"], "error": str(error)})
        report = calibration_report(cases, results)
        report_path=directory / f"calibration-report-{report['calibration_id'][:12]}.json"
        if not report_path.exists():
            write_new(report_path, {**report, "failures": failures, "cases_file": str(selected_cases.resolve())})
        print(json.dumps(report, indent=2))
    else:
        # Bound selection explicitly; source admission controls eligibility,
        # while pending sources can still produce reviewable candidates.
        for source in sources[:max_sources]:
            for start, end, text in windows(source["body"], Settings()):
                try:
                    extracted, trace = model.request("extract", EXTRACT_PROMPT, {
                        "source_spans": source_spans(text), "source_start": start,
                        "source_extraction_notes": source.get("candidate_extraction_notes", []),
                    }, SpanExtraction)
                    for proposal in extracted.claims:
                        claim = expand_span_proposal(proposal, text)
                        result = verify_claim(source, claim, model)
                        result.update(extraction=trace, window={"start": start, "end": end, "claim_limit_reached": len(extracted.claims) == 3})
                        if source["author_status"] != "human_admitted":
                            result["decision"] = "review_required"
                            result["source_review_required"] = True
                        path = results_dir / (result["claim_id"] + ".json")
                        if not path.exists():
                            write_new(path, result)
                    print(json.dumps({"source": source["development_question_id"], "proposed": len(extracted.claims), "window": [start,end]}), flush=True)
                except ValueError as error:
                    failures.append({"source_id": source["source_id"], "window": [start, end], "error": str(error)})
        summary = {"version": VERSION, "mode": mode, "new_model_calls": model.calls,
                   "failure_count": len(failures), "failures": failures,
                   "automatic_passes_are_eligible": False, "reason": "Calibration and publication gate required"}
        write_new(directory / f"extraction-summary-{time.time_ns()}.json", summary)
        print(json.dumps(summary, indent=2))
    export_review(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for argument in ("questions", "corpus", "chroma-db", "publication", "out"):
        prep.add_argument("--" + argument, type=Path, required=True)
    admitted = sub.add_parser("register-admitted")
    admitted.add_argument("--admission-dir", type=Path, required=True)
    admitted.add_argument("--calibration-cases", type=Path, required=True)
    admitted.add_argument("--out", type=Path, required=True)
    rescreen = sub.add_parser("rescreen")
    rescreen.add_argument("--run", type=Path, required=True)
    rescreen.add_argument("--out", type=Path, required=True)
    for name in ("extract", "calibrate"):
        command = sub.add_parser(name)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--max-sources", type=int, default=5, choices=range(1,25))
        command.add_argument("--cases",type=Path,help="A separately versioned human calibration-review file")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.questions,args.corpus,args.chroma_db,args.publication,args.out)
    elif args.command == "register-admitted":
        register_admitted(args.admission_dir,args.calibration_cases,args.out)
    elif args.command == "rescreen":
        rescreen_saved(args.run, args.out)
    else:
        run(args.run,args.command,args.max_sources,args.cases)


if __name__ == "__main__":
    main()
