"""Exercise the real local Chroma-v2 → API → Relabel path without AWS.

Uses an already running Chroma server backed by a COPY of the verified v2
artifact. Writes each response and never alters the source snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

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

    args.out.mkdir(parents=True, exist_ok=True)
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
    return 0 if response.status_code == 200 else 4


if __name__ == "__main__":
    raise SystemExit(main())
