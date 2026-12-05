"""Finish an interrupted v10 extraction from recorded model responses only.

The source subset must be a prefix already fully processed in the original
experiment. Missing responses fail rather than silently requesting new ones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from research.ontology_validation import RecordedModel
from tools.ontology_extraction_v10 import run


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(sources: Path, responses: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite a replay experiment")
    if not responses.is_dir():
        raise ValueError("Recorded responses are missing")

    def no_model_call(*_args, **_kwargs):
        raise RuntimeError("Offline replay encountered a missing model response")

    model = RecordedModel(responses, post=no_model_call)
    summary = run(sources, out, model=model)
    if model.calls:
        raise ValueError("Replay unexpectedly made model calls")
    shutil.copytree(responses, out / "raw" / "model-responses")
    record = {
        "mode": "offline-recorded-response-replay",
        "source_catalog_sha256": _sha(sources),
        "original_response_directory": str(responses),
        "response_files": {
            str(path.relative_to(responses)): _sha(path)
            for path in sorted(responses.rglob("*.json"))
        },
        "model_calls": model.calls,
    }
    (out / "replay-provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.sources, args.responses, args.out), indent=2))
