"""Exercise the real local Chroma-v2 → API → Relabel path without AWS.

Uses an already running Chroma server backed by a COPY of the verified v2
artifact. Writes each response and never alters the source snapshot.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chroma-port", type=int, default=8100)
    parser.add_argument("--topic", default="Should I let my VP of Sales pick the CRM?")
    parser.add_argument("--format", default="x_thread", choices=("x_thread", "linkedin_post", "blog_draft", "youtube_script"))
    parser.add_argument("--skip-writer", action="store_true")
    args = parser.parse_args()
    release = args.release.resolve()
    os.environ.update({
        "ONTOLOGY_RAG_ENABLED": "true",
        "ONTOLOGY_DB_PATH": str(release / "published-evidence.duckdb"),
        "ONTOLOGY_MAPPING_PATH": str(release / "chroma-v2-mapping.json"),
        "ONTOLOGY_RELEASE_PATH": str(release / "release-contract.json"),
        "ONTOLOGY_CHROMA_HOST": "127.0.0.1",
        "ONTOLOGY_CHROMA_PORT": str(args.chroma_port),
        "OLLAMA_BASE": "http://127.0.0.1:11434",
        "EMBED_MODEL": "nomic-embed-text",
        "QLORA_MODEL": "lemkin-qlora",
        "ONTOLOGY_AUDIT_DIR": str(args.out.resolve() / "audits"),
    })
    from backend.main import app, ollama_embed, ontology_retriever
    from fastapi.testclient import TestClient

    if args.out.exists():
        raise ValueError("Refusing to overwrite a recorded smoke experiment")
    args.out.mkdir(parents=True)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    contract = json.loads((release / "release-contract.json").read_text(encoding="utf-8"))
    manifest = {
        "experiment_id": args.out.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "execution_commands": sys.argv,
        "git": {"commit": commit, "dirty": dirty},
        "data": {"source_manifest": "frozen release contract", "source_hashes": {},
                 "processed_dataset_hash": digest(release / "published-snapshot.json"),
                 "split_manifest_hash": "train-only Chroma v2", "gold_eval_hash": "not used in smoke test"},
        "rag": {"persona_profile_hash": "not used by ontology method",
                "chroma_collection": contract["chroma"]["collection"],
                "index_version_or_snapshot": contract["chroma"],
                "embedding_model": "nomic-embed-text"},
        "model": {"model_name": "lemkin-qlora; draft verifier llama3.1",
                  "model_or_adapter_hash": contract["writer"],
                  "config": {"format": args.format, "topic": args.topic}, "random_seed": 42},
        "evaluation": {"evaluator_commit": commit, "judge_model": "llama3.1:latest",
                       "judge_config": "ontology-draft-screen.v1; automated provisional"},
        "environment": {"python_version": sys.version, "package_snapshot": "isolated ontology test environment",
                        "hardware": platform.platform()},
        "outputs": {"raw": "*.json and audits/", "metrics": "supported-response.json",
                    "warnings_and_failures": "supported-response.json quality_screen"},
    }
    (args.out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    health = TestClient(app).get("/health/ontology")
    (args.out / "health.json").write_text(json.dumps(health.json(), indent=2) + "\n")
    if health.status_code != 200 or not health.json().get("available"):
        print(json.dumps({"health_status": health.status_code, "health": health.json()}))
        return 2
    embedding = ollama_embed(args.topic, "http://127.0.0.1:11434", "nomic-embed-text")
    pack = ontology_retriever.retrieve(embedding)
    (args.out / "retrieval.json").write_text(json.dumps(pack, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"retrieval_status": pack["status"], "selected_claims": len(pack["claims"]),
                      "exclusions": pack["exclusions"]}, ensure_ascii=False))
    client = TestClient(app)
    for format_name in ("x_thread", "linkedin_post", "blog_draft", "youtube_script"):
        unsupported = client.post("/generate", json={"method": "ontology_rag", "format": format_name,
                                                     "topic": "How should I select a pet insurance policy for my dog?"})
        (args.out / f"unsupported-{format_name}.json").write_text(
            json.dumps(unsupported.json(), ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"unsupported_format": format_name, "http": unsupported.status_code,
                          "status": unsupported.json().get("status"), "draft": unsupported.json().get("draft")}))
        if unsupported.status_code != 200 or unsupported.json().get("status") != "insufficient_evidence":
            return 3
    if args.skip_writer:
        return 0
    start = time.perf_counter()
    response = client.post("/generate", json={"method": "ontology_rag", "format": args.format, "topic": args.topic})
    (args.out / "supported-response.json").write_text(json.dumps(response.json(), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"supported_http": response.status_code, "status": response.json().get("status"),
                      "seconds": round(time.perf_counter() - start, 1)}))
    if response.status_code != 200:
        return 4
    return 0 if response.json().get("status") == "complete" else 5


if __name__ == "__main__":
    raise SystemExit(main())
