"""Run the approved matched v2 instruction arms one after the other.

The child process is ``python -u -m host_finetune.finetune`` with the frozen
environment. Smoke overrides are removed. Datasets and the v2 protocol are
read only. A non-finite loss, CUDA failure, hash mismatch, or low disk stops
the arm and does not start the next one.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("experiments/EXP-20261108-010-instruction-v2-train")
V2 = Path("experiments/EXP-20261108-007-instruction-pair-v2")
PINS = Path("experiments/EXP-20261108-006-instruction-readiness/config/pins.json")
PYTHON = Path("host_finetune/.venv/Scripts/python.exe")
DISK_FLOOR = 4 * 1024**3
EXPECTED = {
    "control": "a227e673d6abd2be9cfc1b6c6a65b9ab87c75c5b02fdb55ec9d9edfbc4d7fac6",
    "independent": "a2b4bc10fe5965ea7ffe6b1e4def7f51e6803f69d14819743596739e827beb9d",
    "control_splits": "bd5df6e2cb2b29aa73848fe12dc6be29a9b9edfb5030d694a218a147efffbbc4",
    "independent_splits": "90e1213e9f39e2c4a91e5451c5c5d2fcf6fdf005c8555045591d61b0d32502d9",
    "protocol": "10a64a1c9aee19bb1ebefa07d5bfbc4daf2f8fa9f6fca78a777a8e2bf1639de9",
    "prompts": "33f9f89a7be740a96a188ed35a4a4340e55da34ccc9d3bbe01d5b4c6c397215a",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def verify_inputs() -> dict:
    files = {
        "control": V2 / "raw/control.jsonl",
        "independent": V2 / "raw/independent.jsonl",
        "control_splits": V2 / "raw/control_splits.jsonl",
        "independent_splits": V2 / "raw/independent_splits.jsonl",
        "protocol": V2 / "config/evaluation_protocol.json",
        "prompts": V2 / "config/evaluation_prompts.jsonl",
    }
    hashes = {name: sha256_file(path) for name, path in files.items()}
    mismatches = [name for name, digest in hashes.items() if digest != EXPECTED[name]]
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    snapshot = Path(pins["local_snapshot"])
    base = {name: sha256_file(snapshot / name) == digest for name, digest in pins["files"].items()}
    tokenizer = {
        name: sha256_file(Path(pins["tokenizer_path"]) / name) == digest
        for name, digest in pins["tokenizer_hashes"].items()
    }
    outputs = {
        arm: not Path(f"host_finetune/output/instruction_v2_{arm}").exists()
        for arm in ("control", "independent")
    }
    free = shutil.disk_usage(Path.cwd()).free
    report = {
        "hashes": hashes,
        "hash_mismatches": mismatches,
        "base_match": base,
        "tokenizer_match": tokenizer,
        "revision": pins["revision"],
        "outputs_absent": outputs,
        "free_bytes": free,
        "branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip(),
        "commit": git_head(),
    }
    ok = (
        not mismatches
        and all(base.values())
        and all(tokenizer.values())
        and all(outputs.values())
        and report["revision"] == "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
        and report["branch"] == "codex/ft-inst-01"
        and free > DISK_FLOOR
    )
    report["status"] = "PASS" if ok else "FAIL"
    return report


def arm_env(arm: str) -> dict:
    config = json.loads((V2 / "config" / f"{arm}.json").read_text(encoding="utf-8"))
    env = os.environ.copy()
    for name in ("MAX_STEPS", "FINETUNE_TRAIN_HEAD_N"):
        env.pop(name, None)
    env.update(config["environment"])
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def gpu_sample() -> dict:
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used, total, util = [part.strip() for part in text.split(",")]
        return {"used_mib": int(used), "total_mib": int(total), "util_pct": int(util)}
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        return {"error": repr(exc)}


def _bad_line(line: str) -> str | None:
    lowered = line.lower()
    if "cuda out of memory" in lowered or "cuda error" in lowered:
        return "cuda"
    if "loss" in lowered and ("nan" in lowered or "inf" in lowered):
        return "nonfinite"
    return None


def run_arm(arm: str) -> dict:
    dest = Path(f"host_finetune/output/instruction_v2_{arm}")
    if dest.exists():
        raise RuntimeError(f"{dest} already exists")
    before = sha256_file(V2 / "raw" / f"{arm}.jsonl")
    if before != EXPECTED[arm]:
        raise RuntimeError(f"{arm} dataset hash changed")
    free = shutil.disk_usage(Path.cwd()).free
    if free < DISK_FLOOR:
        raise RuntimeError(f"free disk {free} is below {DISK_FLOOR}")
    log_path = ROOT / "raw" / f"{arm}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[train] start {arm} free_bytes={free}", flush=True)
    process = subprocess.Popen(
        [str(PYTHON), "-u", "-m", "host_finetune.finetune"],
        env=arm_env(arm),
        cwd=Path.cwd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    reason = None
    last_status = 0.0
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            problem = _bad_line(line)
            if problem and reason is None:
                reason = problem
                process.terminate()
            now = time.time()
            if "[finetune] METRICS" in line or "[finetune] NEW BEST" in line or "Saving LoRA" in line:
                print(f"[train] {arm} {line.rstrip()}", flush=True)
            elif "loss" in line and now - last_status > 60:
                sample = gpu_sample()
                free_now = shutil.disk_usage(Path.cwd()).free
                print(
                    f"[train] {arm} {line.rstrip()} gpu={sample} free_bytes={free_now}",
                    flush=True,
                )
                last_status = now
                if free_now < DISK_FLOOR and reason is None:
                    reason = "disk"
                    process.terminate()
    code = process.wait()
    elapsed = time.time() - started
    after = sha256_file(V2 / "raw" / f"{arm}.jsonl")
    result = {
        "arm": arm,
        "returncode": code,
        "stop_reason": reason,
        "elapsed_seconds": elapsed,
        "dataset_unchanged": before == after == EXPECTED[arm],
        "gpu_end": gpu_sample(),
        "free_bytes_end": shutil.disk_usage(Path.cwd()).free,
    }
    state_path = dest / "checkpoint-1130" 
    trainer_state = None
    candidates = list(dest.glob("checkpoint-*/trainer_state.json"))
    if candidates:
        trainer_state = json.loads(max(candidates, key=lambda path: path.stat().st_mtime).read_text(encoding="utf-8"))
        result["global_step"] = trainer_state.get("global_step")
        result["best_metric"] = trainer_state.get("best_metric")
        result["best_model_checkpoint"] = trainer_state.get("best_model_checkpoint")
        result["log_history"] = trainer_state.get("log_history")
    best_index = dest.parent / f"{dest.name}_best_metrics" / "index.json"
    if best_index.is_file():
        result["best_metrics"] = json.loads(best_index.read_text(encoding="utf-8"))
    adapter = dest / "adapter_model.safetensors"
    result["adapter_bytes"] = adapter.stat().st_size if adapter.is_file() else 0
    result["adapter_sha256"] = sha256_file(adapter) if adapter.is_file() else None
    result["status"] = "PASS" if code == 0 and reason is None and result["adapter_bytes"] > 0 and result["dataset_unchanged"] else "FAIL"
    dump(ROOT / "metrics" / f"{arm}.json", result)
    print(f"[train] end {arm} status={result['status']} step={result.get('global_step')} seconds={elapsed:.0f}", flush=True)
    if result["status"] != "PASS":
        raise RuntimeError(f"{arm} failed: {result}")
    return result


def write_manifest(status: str, warnings: list[str]) -> None:
    import yaml
    commit = git_head()
    manifest = {
        "experiment_id": ROOT.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "git": {"commit": commit, "dirty": True},
        "execution_commands": [sys.executable + " -B -m host_finetune.instruction_train"],
        "data": {
            "source_manifest": "frozen v2 datasets and protocol, hashed before training",
            "source_hashes": EXPECTED,
            "processed_dataset_hash": {"control": EXPECTED["control"], "independent": EXPECTED["independent"]},
            "split_manifest_hash": {"control": EXPECTED["control_splits"], "independent": EXPECTED["independent_splits"]},
            "gold_eval_hash": sha256_file(Path("data/openai_ft/lemkin_gold_eval.jsonl")),
        },
        "rag": {key: "n/a: retrieval off" for key in ("persona_profile_hash", "chroma_collection", "index_version_or_snapshot", "embedding_model")},
        "model": {
            "model_name": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
            "model_or_adapter_hash": "base safetensors f6c8ab7a8b2790ce56f3ae3946ad39866fc5250b51b277c9d0eee83ac4f26a92; adapters recorded after each arm",
            "config": "experiments/EXP-20261108-007-instruction-pair-v2/config/{control,independent}.json",
            "random_seed": 42,
        },
        "evaluation": {
            "evaluator_commit": commit,
            "judge_model": "qwen2.5:14b deferred until both arms finish",
            "judge_config": "experiments/EXP-20261108-009-instruction-judge-v3/config/judge_protocol.json",
        },
        "environment": {
            "python_version": sys.version,
            "package_snapshot": "config/packages.txt",
            "hardware": platform.platform() + " RTX5070Ti",
        },
        "outputs": {
            "raw": ["raw/"],
            "metrics": ["metrics/"],
            "warnings_and_failures": warnings,
        },
    }
    (ROOT / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")


def main() -> None:
    if ROOT.exists() and (ROOT / "metrics/control.json").exists():
        raise RuntimeError("training experiment already has a control result; do not overwrite")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "config").mkdir(exist_ok=True)
    (ROOT / "raw").mkdir(exist_ok=True)
    (ROOT / "metrics").mkdir(exist_ok=True)
    preflight = verify_inputs()
    dump(ROOT / "raw/preflight.json", preflight)
    if preflight["status"] != "PASS":
        write_manifest("FAIL_preflight", ["preflight failed"])
        raise RuntimeError(json.dumps(preflight))
    for arm in ("control", "independent"):
        text = (V2 / "config" / f"{arm}_command.txt").read_text(encoding="utf-8")
        (ROOT / "config" / f"{arm}_command.txt").write_text(text, encoding="utf-8")
        (ROOT / "config" / f"{arm}.json").write_text((V2 / "config" / f"{arm}.json").read_text(encoding="utf-8"), encoding="utf-8")
    (ROOT / "config/packages.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    write_manifest("running_training", ["Training approved by the user on 2026-11-08. Evaluation has not started."])
    (ROOT / "notes.md").write_text(
        "# Matched v2 instruction training\n\n"
        "Question: does independent instruction construction change held-out writing relative to the original instruction, under matched targets and optimization?\n\n"
        "Control trains first, then independent, on one RTX 5070 Ti. Frozen datasets, seed 42, and the v2 protocol stay unchanged. Training loss does not select a winner.\n",
        encoding="utf-8",
    )
    results = []
    try:
        for arm in ("control", "independent"):
            results.append(run_arm(arm))
    except Exception as exc:
        dump(ROOT / "metrics/training_summary.json", {"status": "FAIL", "error": repr(exc), "arms": results})
        write_manifest("FAIL_training", [repr(exc)])
        raise
    comparable = (
        len(results) == 2
        and results[0]["status"] == results[1]["status"] == "PASS"
        and results[0].get("global_step") == results[1].get("global_step")
        and results[0]["dataset_unchanged"]
        and results[1]["dataset_unchanged"]
    )
    summary = {"status": "PASS" if comparable else "FAIL", "directly_comparable": comparable, "arms": results}
    dump(ROOT / "metrics/training_summary.json", summary)
    write_manifest("TRAINED_evaluation_pending", ["Both arms finished. Paired evaluation has not run. Training loss is not a winner."])
    print(json.dumps({"training": summary["status"], "steps": [item.get("global_step") for item in results]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
