#!/usr/bin/env python3
"""Verify real Chroma HTTP -> local Ollama -> FastAPI with copied data only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.verify_ontology_release import verify
from tools.ontology_smoke import call


def wait_ready(url: str, processes: list[subprocess.Popen], timeout: int = 90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError("Local runtime exited; inspect raw/server.log")
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(1)
    raise TimeoutError(f"Runtime did not become ready: {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=ROOT / "data/ontology")
    parser.add_argument("--formats", nargs="+", default=["linkedin_post", "x_thread", "blog_draft", "youtube_script"])
    parser.add_argument("--topic", default="Why raising prices is not a growth strategy for SaaS companies")
    parser.add_argument("--questions", type=Path, help="Optional frozen development questions for retrieval-only coverage preflight")
    parser.add_argument("--retrieval-only", action="store_true", help="Verify 24-question evidence coverage without invoking the writer")
    parser.add_argument("--generate-questions", action="store_true", help="Call the fifth-method API for every supplied development question")
    parser.add_argument("--web-relay", action="store_true", help="Smoke-test the built Next.js relay against the local backend")
    args = parser.parse_args()
    if args.generate_questions and not args.questions:
        parser.error("--generate-questions requires --questions")
    if args.out.exists():
        raise SystemExit("Refusing to overwrite an earlier run")
    verification = verify(args.release, args.package)
    args.out.mkdir(parents=True)
    raw = args.out / "raw"
    raw.mkdir()
    contract = json.loads((args.release / "release-contract.json").read_text())
    manifest = {
        "experiment_id": args.out.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "execution_commands": [sys.argv],
        "git": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "dirty": True},
        "data": {"verification": verification, "release_contract": contract},
        "rag": contract["chroma"], "model": contract["writer"], "seed": 42,
        "evaluation": {"judge_model": None, "kind": "runtime verification, not a quality benchmark"},
        "environment": {"python": sys.version, "hardware": platform.platform()},
        "outputs": {"raw": "raw/", "metrics": "checks.json", "warnings_and_failures": "checks.json"},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (args.out / "packages.txt").write_text(packages)
    runtime = args.out / "runtime"
    shutil.copytree(args.package / "chroma", runtime)
    marker = runtime / ".ontology_snapshot_ready"
    marker.write_text(contract["files"]["package-files.sha256"] + "\n")
    environment = {
        **os.environ, "ANONYMIZED_TELEMETRY": "False", "OLLAMA_BASE": "http://127.0.0.1:11434",
        "ONTOLOGY_RAG_ENABLED": "true", "ONTOLOGY_CHROMA_HOST": "127.0.0.1", "ONTOLOGY_CHROMA_PORT": "8111",
        "ONTOLOGY_DB_PATH": str(args.release / "published-evidence.duckdb"),
        "ONTOLOGY_MAPPING_PATH": str(args.release / "chroma-v2-mapping.json"),
        "ONTOLOGY_RELEASE_PATH": str(args.release / "release-contract.json"),
        "ONTOLOGY_SEED_MARKER": str(marker), "ONTOLOGY_AUDIT_DIR": str(raw / "audit"),
    }
    processes = []
    checks = []
    supported_results = []
    try:
        with (raw / "server.log").open("w") as log:
            processes.append(subprocess.Popen([
                str(Path(sys.executable).parent / "chroma"), "run", "--path", str(runtime),
                "--host", "127.0.0.1", "--port", "8111",
            ], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT))
            wait_ready("http://127.0.0.1:8111/api/v2/heartbeat", processes)
            processes.append(subprocess.Popen([
                sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8112",
            ], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT))
            wait_ready("http://127.0.0.1:8112/healthz", processes)
            base = "http://127.0.0.1:8112"
            status = call(base, "/health/ontology")
            (raw / "readiness.json").write_text(json.dumps(status, indent=2) + "\n")
            if not status.get("available"):
                raise RuntimeError(f"Ontology unavailable: {status}")
            if args.web_relay:
                web_environment = {**environment, "API_INTERNAL_URL": base, "PORT": "8113"}
                processes.append(subprocess.Popen([
                    "npm", "run", "start", "--", "-p", "8113", "-H", "127.0.0.1",
                ], cwd=ROOT / "web", env=web_environment, stdout=log, stderr=subprocess.STDOUT))
                wait_ready("http://127.0.0.1:8113/generate", processes)
                web_status = call("http://127.0.0.1:8113", "/api/ontology/status")
                if not web_status.get("available") or web_status.get("documents") != 21_193:
                    raise AssertionError(f"Next.js ontology status relay failed: {web_status}")
                web_refusal = call("http://127.0.0.1:8113", "/api/generate", {
                    "method": "ontology_rag", "format": "blog_draft", "topic": "How to bake a chocolate cake"})
                if web_refusal.get("status") != "insufficient_evidence" or web_refusal.get("draft") is not None:
                    raise AssertionError("Next.js generation relay did not preserve ontology refusal")
                (raw / "web-relay.json").write_text(json.dumps(
                    {"ontology_status": web_status, "unsupported_generation": web_refusal}, indent=2) + "\n")
                checks.append({"name": "web_relay", "status": "passed"})
            if args.questions:
                import requests
                from backend.ontology import OntologyRetriever
                from backend.ontology_relevance import screen_relevance
                frozen = json.loads(args.questions.read_text(encoding="utf-8"))["questions"]
                if len(frozen) != 24:
                    raise ValueError("Expected all 24 frozen development questions")
                retriever = OntologyRetriever(environ=environment)
                coverage = []
                for question in frozen:
                    embedded = requests.post("http://127.0.0.1:11434/api/embed",
                                             json={"model": "nomic-embed-text", "input": question["topic"]},
                                             timeout=120)
                    embedded.raise_for_status()
                    vector = embedded.json()["embeddings"][0]
                    evidence = retriever.retrieve(
                        vector, topic=question["topic"],
                        relevance_checker=lambda topic, claims: screen_relevance(
                            topic, claims, base_url="http://127.0.0.1:11434", model="llama3.1:8b"),
                    )
                    coverage.append({"question_id": question["id"], "topic": question["topic"],
                                     "status": evidence["status"],
                                     "selected_claim_ids": [row["assertion_id"] for row in evidence.get("claims", [])],
                                     "excluded": evidence.get("exclusions", []),
                                     "topic_relevance": evidence.get("topic_relevance")})
                    print(json.dumps({"question": question["id"], "ontology_status": evidence["status"]}), flush=True)
                (raw / "development-coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
                if args.generate_questions:
                    generated = []
                    for question in frozen:
                        started = time.perf_counter()
                        try:
                            response = call(base, "/generate", {"method": "ontology_rag", "format": question["format"],
                                                                "topic": question["topic"]})
                            row = {"question_id": question["id"], "status": response["status"],
                                   "elapsed_seconds": round(time.perf_counter() - started, 3),
                                   "response": response, "error": None}
                        except Exception as error:
                            row = {"question_id": question["id"], "status": "error",
                                   "elapsed_seconds": round(time.perf_counter() - started, 3),
                                   "response": None, "error": str(error)}
                        generated.append(row)
                        (raw / f"development-{question['id']}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
                        print(json.dumps({"question": question["id"], "generation_status": row["status"]}), flush=True)
                    (raw / "development-generation-summary.json").write_text(json.dumps({
                        "questions": len(generated),
                        "completed": sum(row["status"] == "complete" for row in generated),
                        "insufficient_evidence": sum(row["status"] == "insufficient_evidence" for row in generated),
                        "draft_withheld": sum(row["status"] == "draft_withheld" for row in generated),
                        "errors": sum(row["status"] == "error" for row in generated),
                    }, indent=2) + "\n")
            for name, topic, medium in ([] if args.retrieval_only else [
                ("unsupported", "How to bake a chocolate cake", "blog_draft"),
                *[(medium, args.topic, medium) for medium in args.formats],
            ]):
                started = time.perf_counter()
                result = call(base, "/generate", {"method": "ontology_rag", "format": medium, "topic": topic})
                (raw / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
                audit = json.loads((raw / "audit" / f"{result['request_id']}.json").read_text())
                if name == "unsupported":
                    assert result["status"] == "insufficient_evidence" and result["draft"] is None
                    assert audit["writer_called"] is False
                else:
                    assert result["status"] == "complete" and result["draft"]
                    assert audit["writer_called"] is True
                    assert result["sources"] and all(
                        claim["support_quote"] in source["text"]
                        for claim, source in zip(result["evidence_pack"]["claims"], result["sources"])
                    )
                    assert result["finish_reason"] in {"stop", "length"}
                    supported_results.append((result, audit))
                checks.append({"name": name,
                               "status": "completed_with_quality_warnings" if any(
                                   isinstance(item, dict) and item.get("status") in {"fail", "warn"}
                                   for item in (result.get("checks") or {}).values()
                               ) else "passed",
                               "seconds": round(time.perf_counter() - started, 3),
                               "finish_reason": result.get("finish_reason"), "draft_checks": result.get("checks")})
                print(json.dumps(checks[-1]), flush=True)
            if "automatic-evidence.json" in contract["files"] and not args.retrieval_only:
                automatic_hits = [
                    (result, audit, claim)
                    for result, audit in supported_results
                    for claim in result["evidence_pack"]["claims"]
                    if claim.get("validation_origin") == "automated"
                ]
                if not automatic_hits:
                    raise AssertionError("No automatically validated claim was retrieved for a supported smoke-test brief")
                result, audit, claim = automatic_hits[0]
                (raw / "automatic-claim.json").write_text(json.dumps(
                    {"result": result, "selected_automatic_claim": claim, "audit": audit}, indent=2) + "\n")
                assert result["status"] == "complete" and result["draft"]
                assert claim["assertion_id"].startswith("automatic:")
                assert claim["support_quote"] in result["sources"][0]["text"] or any(
                    claim["support_quote"] in source["text"] for source in result["sources"])
                assert audit["writer_called"] is True
                checks.append({"name": "automatic_claim", "status": "passed",
                               "assertion_id": claim["assertion_id"],
                               "draft_word_count": result["metrics"]["word_count"],
                               "finish_reason": result.get("finish_reason")})
                print(json.dumps(checks[-1]), flush=True)
    except Exception as error:
        checks.append({"status": "failed", "error": str(error)})
        raise
    finally:
        for process in reversed(processes):
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        (args.out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("End-to-end local runtime checks completed; inspect saved drafts separately for quality.")


if __name__ == "__main__":
    main()
