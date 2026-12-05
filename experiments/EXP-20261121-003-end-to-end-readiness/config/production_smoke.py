"""One checkpoint-250 load, then production-length blogs and bounded component smokes.

Writes one JSON object per completed request so a stopped run can resume.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import unsloth  # noqa: F401  # import before transformers

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from host_finetune.checkpoint250_pipeline import (  # noqa: E402
    CHECKPOINT,
    EXPECTED_SHA256,
    GenerationRequest,
    PipelineError,
    base_model_snapshot,
    complete,
    load_adapter,
    prepare_request,
    verify_checkpoint,
)
from host_finetune.relabel_continuations import sentence_final  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "raw" / "production_generations.jsonl"
DEAR_REVOPS = "Dear SaaStr: Should a $4M ARR company hire a RevOps lead before a VP of Sales?"
DEAR_USAGE = "Dear SaaStr: Does usage-based pricing work for a workflow tool sold to finance teams?"
PROCUREMENT = "A procurement review changes the first sales cycle more than the demo does"
SECOND = "The second product should wait until the first one renews without the founder"

JOBS = [
    {"id": "dear-revops", "medium": "blog", "budget": "production", "seed": 250, "topic": DEAR_REVOPS},
    {"id": "dear-revops-repeat", "medium": "blog", "budget": "production", "seed": 250, "topic": DEAR_REVOPS},
    {"id": "dear-usage", "medium": "blog", "budget": "production", "seed": 251, "topic": DEAR_USAGE},
    {"id": "procurement", "medium": "blog", "budget": "production", "seed": 252, "topic": PROCUREMENT},
    {"id": "second-product", "medium": "blog", "budget": "production", "seed": 253, "topic": SECOND},
    {"id": "dear-revops-october", "medium": "blog", "budget": "october", "seed": 250, "topic": DEAR_REVOPS},
    {"id": "linkedin-procurement", "medium": "linkedin", "budget": "production", "seed": 254, "topic": PROCUREMENT},
    {"id": "x-second-product", "medium": "x", "budget": "production", "seed": 255, "topic": SECOND},
    {"id": "persona-64", "medium": "blog", "budget": "october", "seed": 256, "topic": PROCUREMENT, "persona": True, "max_new_tokens": 64},
    {"id": "format-spec-64", "medium": "blog", "budget": "october", "seed": 257, "topic": PROCUREMENT, "format_spec": True, "max_new_tokens": 64},
    {"id": "dense-64", "medium": "blog", "budget": "october", "seed": 258, "topic": "making the first sales hire", "dense": True, "max_new_tokens": 64},
]


def resources() -> dict:
    gpu = "unavailable"
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    except Exception as exc:
        gpu = f"nvidia-smi failed: {exc}"
    ram = "unavailable"
    try:
        ram = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize | ConvertTo-Json -Compress)",
            ],
            text=True,
        ).strip()
    except Exception as exc:
        ram = f"ram query failed: {exc}"
    return {"nvidia_smi_used_total_util": gpu, "ram_kb": ram}


def finished_ids() -> set[str]:
    if not OUT.is_file():
        return set()
    found = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            found.add(json.loads(line)["id"])
    return found


def missing_snapshot_error() -> str:
    """Call the real loader with a missing snapshot and stop before any download."""
    import host_finetune.checkpoint250_pipeline as pipe

    original = pipe.base_model_snapshot
    pipe.base_model_snapshot = lambda: r"C:\missing\checkpoint250-snapshot"
    try:
        pipe.load_adapter()
    except PipelineError as exc:
        return str(exc)
    finally:
        pipe.base_model_snapshot = original
    raise SystemExit("a missing snapshot did not raise")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    digest = verify_checkpoint()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"adapter hash {digest} is not checkpoint 250")
    snapshot = base_model_snapshot()
    if not Path(snapshot).exists():
        raise SystemExit(f"base snapshot missing: {snapshot}")
    done = finished_ids()
    pending = [job for job in JOBS if job["id"] not in done]
    header = {
        "id": "_session",
        "adapter": str(CHECKPOINT),
        "adapter_sha256": digest,
        "base_model_snapshot": snapshot,
        "missing_snapshot_error_example": missing_snapshot_error(),
        "resources_before_load": resources(),
        "pending": [job["id"] for job in pending],
    }
    if "_session" not in done:
        with OUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(header) + "\n")
    if not pending:
        print("all jobs already saved")
        return
    model, tokenizer = load_adapter()
    try:
        for job in pending:
            request = GenerationRequest(
                topic=job["topic"],
                medium=job["medium"],
                budget=job["budget"],
                persona=job.get("persona", False),
                format_spec=job.get("format_spec", False),
                dense=job.get("dense", False),
                lightrag=False,
                seed=job["seed"],
                max_new_tokens=job.get("max_new_tokens"),
            )
            started = time.perf_counter()
            print(f"start {job['id']}", flush=True)
            retriever = None
            if request.dense:
                from host_finetune.demo_backend import _dense_retriever

                retriever = _dense_retriever()
            try:
                prepared, rendered, payload = prepare_request(request, retriever)
                record = complete(model, tokenizer, prepared, rendered, payload)
                record["id"] = job["id"]
                record["seconds"] = round(time.perf_counter() - started, 1)
                record["sentence_final"] = sentence_final(record["answer"])
                record["answer_characters"] = len(record["answer"])
                record["resources_after"] = resources()
                record["error"] = None
            except Exception as exc:
                record = {
                    "id": job["id"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "seconds": round(time.perf_counter() - started, 1),
                    "resources_after": resources(),
                }
            with OUT.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"saved {job['id']} error={record.get('error')} seconds={record.get('seconds')}", flush=True)
    finally:
        del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        with OUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"id": "_unloaded", "resources": resources()}) + "\n")


if __name__ == "__main__":
    main()
