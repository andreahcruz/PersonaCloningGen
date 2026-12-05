"""64-token checkpoint-250 sample using the saved LightRAG excerpts.

Does not query LightRAG again and does not turn retrieval on by default.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import unsloth  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from host_finetune.checkpoint250_pipeline import GenerationRequest, generate  # noqa: E402

QUERY = Path(__file__).resolve().parents[1] / "raw" / "lightrag_query.json"
OUT = Path(__file__).resolve().parents[1] / "raw" / "lightrag_generation.json"


def main() -> None:
    saved = json.loads(QUERY.read_text(encoding="utf-8"))
    if not saved.get("partial_index") or saved.get("hit_count", 0) < 1:
        raise SystemExit("no validated LightRAG excerpts to sample")

    def retriever(topic: str, medium: str) -> dict:
        del topic, medium
        return {"hits": saved["hits"], "backend": "lightrag", "partial_index": True}

    request = GenerationRequest(
        topic=saved["query"],
        medium="blog",
        budget="october",
        lightrag=True,
        dense=False,
        max_new_tokens=64,
        seed=259,
    )
    record = generate(request, retriever=retriever)
    record.pop("generated_token_ids", None)
    record["quality_improvement_claimed"] = False
    record["source_ids"] = [hit.get("source_id") for hit in saved["hits"]]
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "stop_reason": record["stop_reason"],
        "new_tokens": len(record.get("answer") or ""),
        "prompt_tokens": record["prompt_tokens"],
        "excerpt_count": record["excerpt_count"],
        "retrieval": record["retrieval"],
        "status": record["validation_status"],
    }, indent=2))


if __name__ == "__main__":
    main()
