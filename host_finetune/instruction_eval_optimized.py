"""Isolated execution candidate. CPU plan by default; GPU execution requires two flags.

Never writes EXP-010. Batch-2 uses a shared RNG stream per stable batch, NOT
per-row RNG equivalence. Atomic batch files are authoritative; JSONL is an export.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from host_finetune import instruction_eval as reference
from host_finetune.instruction_judge import build_messages, request_body

VERSION = "instruction-execution.v1"
TASKS = ("complete_blog", "opening", "continuation")
REPO = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def key(row):
    return (row["arm"], row["id"], row["seed"])


def judge_request(task_text: str, candidate: str) -> dict:
    # Whitelist input fields structurally. Ordinary words are never arm metadata.
    messages, _, limits = build_messages(task_text, candidate)
    body = request_body(messages)
    payload = json.loads(body["messages"][1]["content"])
    if set(payload) != {"task", "candidate_text"}:
        raise ValueError("unexpected judge payload fields")
    return {"body": body, "limits": limits}


def score_candidate(task_text, candidate):
    prepared = judge_request(task_text, candidate)
    attempts, scores = [], None
    for _ in range(2):
        reference.judge_identity()
        response = reference._ollama("/api/chat", prepared["body"])
        scores = reference.parse_model_scores((response.get("message") or {}).get("content") or "")
        attempts.append(response)
        if scores is not None:
            break
    final = reference.apply_caps(scores, prepared["limits"]["caps"])
    return {"scores": final, "valid": final is not None, "attempts": attempts,
            "request_sha256": digest(prepared["body"]), "limits": prepared["limits"]}


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def finish_manifest(root, status):
    import yaml
    path = root / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    manifest["status"] = status
    # JSON is valid YAML; use the same durable replacement primitive.
    atomic_json(path, manifest)


@contextmanager
def exclusive_run(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "writer.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink()


def select_prompts(prompts, benchmark: bool):
    if len({p["id"] for p in prompts}) != len(prompts):
        raise ValueError("duplicate prompt ids")
    if not benchmark:
        return prompts
    # Six input-length strata per task, frozen metadata only, no output inspection.
    selected = []
    for task in TASKS:
        pool = sorted((p for p in prompts if p["task"] == task),
                      key=lambda p: (p["prompt_tokens"], p["id"]))
        if len(pool) < 6:
            raise ValueError("benchmark requires six prompts per task")
        selected.extend(pool[round(i * (len(pool) - 1) / 5)] for i in range(6))
    return selected


def tokenize_prompts(prompts, tokenizer):
    cached = {}
    for p in prompts:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=False, add_generation_prompt=True)
        # Preserve reference tokenizer defaults, including special-token behavior.
        encoded = tokenizer(rendered)
        ids = list(encoded["input_ids"])
        if len(ids) >= 2048:
            raise ValueError("prompt exhausts context; refusing truncation")
        budget = min(int(p["max_new_tokens"]), 2048 - len(ids))
        if budget != int(p["max_new_tokens"]):
            raise ValueError("frozen output budget would be reduced")
        cached[p["id"]] = {**p, "input_ids": ids, "budget": budget}
    return cached


def cpu_plan(prompts):
    # Tokenizers/config only: no model loading and no CUDA calls.
    from transformers import AutoTokenizer
    caches = []
    for arm in ("control", "independent"):
        tokenizer = AutoTokenizer.from_pretrained(REPO / "host_finetune/output" / ("instruction_v2_" + arm), local_files_only=True)
        caches.append(tokenize_prompts(prompts, tokenizer))
    if caches[0] != caches[1]:
        raise ValueError("adapter tokenizers produce different inputs")
    measured = [{**p, "prompt_tokens": len(caches[0][p["id"]]["input_ids"])} for p in prompts]
    return select_prompts(measured, True)


def schedule(prompts, cached, arm, batch_size):
    if batch_size not in (1, 2):
        raise ValueError("only reference batch 1 or experimental batch 2")
    jobs = [{**cached[p["id"]], "arm": arm, "seed": seed}
            for p in prompts for seed in reference.SEEDS]
    if batch_size == 1:
        groups = [[job] for job in jobs]
    else:
        buckets = {}
        for job in jobs:
            buckets.setdefault((job["task"], job["seed"], job["budget"]), []).append(job)
        groups = []
        for bucket in sorted(buckets):
            ordered = sorted(buckets[bucket], key=lambda r: (len(r["input_ids"]), r["id"]))
            groups.extend(ordered[i:i + 2] for i in range(0, len(ordered), 2))
    return [{"batch_id": digest([key(j) for j in group]), "jobs": group,
             "seed": group[0]["seed"], "budget": group[0]["budget"]} for group in groups]


def left_pad(jobs, pad_id):
    width = max(len(j["input_ids"]) for j in jobs)
    return {"input_ids": [[pad_id] * (width - len(j["input_ids"])) + j["input_ids"] for j in jobs],
            "attention_mask": [[0] * (width - len(j["input_ids"])) + [1] * len(j["input_ids"]) for j in jobs]}


def trim_output(ids, eos_ids, budget):
    for i, token in enumerate(ids):
        if token in eos_ids:
            return ids[:i + 1], "eos"
    return ids, "length" if len(ids) == budget else "unexpected_short_output"


def load_batch(path, identity, batch):
    if not path.exists():
        return None
    envelope = json.loads(path.read_text(encoding="utf-8"))
    value = envelope["payload"]
    if envelope["sha256"] != digest(value) or value["identity"] != identity:
        raise ValueError("corrupt batch or incompatible run identity")
    if value["batch_id"] != batch["batch_id"] or [key(r) for r in value["rows"]] != [key(j) for j in batch["jobs"]]:
        raise ValueError("batch membership mismatch")
    return value


def save_batch(path, payload):
    if path.exists():
        raise FileExistsError(path)
    atomic_json(path, {"payload": payload, "sha256": digest(payload)})


def export_jsonl(root, batches, identity):
    rows = []
    for batch in batches:
        saved = load_batch(root / "raw" / "batches" / (batch["batch_id"] + ".json"), identity, batch)
        if saved is not None:
            rows.extend(saved["rows"])
    if len({key(r) for r in rows}) != len(rows):
        raise ValueError("duplicate output keys")
    path = root / "raw/generations.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return rows


def validate_generation_rows(rows, prompts):
    expected = {(arm, p["id"], seed) for arm in ("control", "independent")
                for p in prompts for seed in reference.SEEDS}
    if len(rows) != len(expected) or {key(r) for r in rows} != expected:
        raise ValueError("judging requires all unique frozen cells from both arms")
    lookup = {p["id"]: p for p in prompts}
    for row in rows:
        p = lookup[row["id"]]
        if any(row[field] != p[field] for field in ("prompt", "task", "group_id", "max_new_tokens")):
            raise ValueError("generation metadata differs from frozen prompts")


def finalize_generation(root, batches, identity, mode, session_seconds):
    rows = export_jsonl(root, batches, identity)
    saved = [load_batch(root / "raw/batches" / (b["batch_id"] + ".json"), identity, b) for b in batches]
    summary = {"status": "completed", "outputs": len(rows), "identity": identity, "by_task": {},
               "total_generation_seconds": sum(b["generation_seconds"] for b in saved),
               "total_batch_wall_seconds": sum(b["wall_seconds"] for b in saved),
               "peak_allocated_bytes": max(b["peak_allocated_bytes"] for b in saved),
               "peak_reserved_bytes": max(b["peak_reserved_bytes"] for b in saved),
               "session_wall_seconds": session_seconds}
    for task in TASKS:
        warm = [b for b in saved if b["rows"][0]["task"] == task and not b["cold_first_batch_in_process"]]
        seconds = sum(b["generation_seconds"] for b in warm)
        summary["by_task"][task] = {"warm_batches": len(warm), "generation_seconds": seconds,
            "outputs": sum(len(b["rows"]) for b in warm),
            "tokens_per_second": sum(r["output_tokens"] for b in warm for r in b["rows"]) / seconds if seconds else None}
    atomic_json(root / "metrics/summary.json", summary)
    finish_manifest(root, "benchmark_complete" if mode == "benchmark" else "generation_complete")


def run_judge(args, prompts):
    if not args.execute or not args.gpu_idle_confirmed:
        raise ValueError("judging requires --execute --gpu-idle-confirmed after explicit approval")
    if not args.generation_file or len(args.generation_file) != 2:
        raise ValueError("provide two --generation-file paths, one per arm")
    root = Path(args.run_dir).resolve()
    if root.parent != (REPO / "experiments").resolve() or not root.name.startswith("EXP-") or root == (REPO / reference.ROOT).resolve():
        raise ValueError("requires a separate experiments/EXP-* directory")
    sources = [Path(p).resolve() for p in args.generation_file]
    if any(root == p or root in p.parents for p in sources):
        raise ValueError("judge output must be separate from generation inputs")
    rows = [r for p in sources for r in reference.load_jsonl(p)]
    validate_generation_rows(rows, prompts)
    rows.sort(key=lambda row: reference.blind_key(row["group_id"], row["seed"], row["task"]))
    spec = {"version": VERSION, "mode": "judge", "source_hashes": {str(p): reference.sha256_file(p) for p in sources},
            "adapter_files": "identities inherited from generation runs; input hashes recorded",
            "base_sha256": "n/a: judge loads no candidate model",
            "source_sha256": {name: reference.sha256_file(REPO / "host_finetune" / name)
                              for name in ("instruction_eval_optimized.py", "instruction_eval.py", "instruction_judge.py")}}
    from host_finetune.instruction_judge import JUDGE_DIGEST
    spec["judge_digest"] = JUDGE_DIGEST
    batches = [{"batch_id": digest(key(r)), "jobs": [r]} for r in rows]
    with exclusive_run(root):
        prepare_manifest(root, spec)
        identity = digest(spec)
        profile = reference.style_profile()
        atomic_json(root / "config/style_profile.json", {"n": profile["n"], "sha256": profile["sha256"]})
        for batch in batches:
            path = root / "raw/batches" / (batch["batch_id"] + ".json")
            if load_batch(path, identity, batch) is not None:
                continue
            row = batch["jobs"][0]
            start = time.perf_counter()
            judged = score_candidate(row["prompt"], row["text"]) if row["text"].strip() else {"scores": None, "valid": False}
            scores, status = reference.cell_scores(row["text"], judged["scores"], judged["valid"])
            record = {**row, "scores": scores, "mean": reference.mean_score(scores), "status": status,
                      "format_ok": reference.format_adherent(row["task"], row["text"]),
                      "repetition": reference.repeated_4gram_fraction(row["text"]) if row["text"].strip() else None,
                      "style_distance": reference.style_distance(row["text"], profile["profile"]) if row["text"].strip() and profile["profile"] else None}
            save_batch(path, {"identity": identity, "batch_id": batch["batch_id"], "rows": [record],
                              "judge": judged, "wall_seconds": time.perf_counter() - start})
            print(json.dumps({"judged_key": key(row), "status": status}), flush=True)
        records = export_jsonl(root, batches, identity)
        atomic_json(root / "metrics/paired_eval.json", reference.summarize(records))
        finish_manifest(root, "judged_missing_scores" if any(r["status"] == "judge_missing" for r in records) else "judged_complete")


def gpu_snapshot():
    try:
        return subprocess.check_output([
            "nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    except Exception as exc:
        return "unavailable: " + str(exc)


def identity_spec(args, cached, batches):
    adapter = REPO / "host_finetune/output" / ("instruction_v2_" + args.arm)
    names = ("adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    return {"version": VERSION, "arm": args.arm, "batch_size": args.batch_size,
            "benchmark": args.mode == "benchmark", "base_revision": reference.REVISION,
            "prompt_sha256": reference.sha256_file(reference.PROMPTS),
            "source_sha256": {name: reference.sha256_file(REPO / "host_finetune" / name)
                              for name in ("instruction_eval_optimized.py", "instruction_eval.py", "instruction_judge.py")},
            "adapter_files": {name: reference.sha256_file(adapter / name) for name in names},
            "tokenized_inputs_sha256": digest(cached),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "transformers", "unsloth", "unsloth_zoo", "peft", "bitsandbytes")},
            "batches": [b["batch_id"] for b in batches],
            "seeds": list(reference.SEEDS), "sampling": {"temperature": .7, "top_p": .9, "repetition_penalty": 1.15},
            "rng_policy": "reset seed per stable batch; shared stream for batch2; no bitwise equivalence claim"}


def prepare_manifest(root, spec):
    import yaml
    if not root.name.startswith("EXP-") or root.parent.resolve() != (REPO / "experiments").resolve():
        raise ValueError("use a new experiments/EXP-* directory")
    if root.resolve() == (REPO / reference.ROOT).resolve():
        raise ValueError("never write the active experiment")
    run_config = root / "config/execution.json"
    if run_config.exists():
        if json.loads(run_config.read_text(encoding="utf-8")) != spec:
            raise ValueError("resume configuration changed")
        if not (root / "manifest.yaml").exists():
            raise ValueError("interrupted initialization; use a fresh run directory")
        return
    if any(p.name != "writer.lock" for p in root.iterdir()):
        raise ValueError("new run directory must be empty")
    atomic_json(run_config, spec)
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (root / "config/packages.txt").write_text(packages, encoding="utf-8")
    inherited = yaml.safe_load((REPO / reference.ROOT / "manifest.yaml").read_text(encoding="utf-8"))
    inherited.update(experiment_id=root.name, timestamp=datetime.now(timezone.utc).isoformat(),
                     status="prepared_no_results", execution_commands=[subprocess.list2cmdline([sys.executable, "-B", "-m", "host_finetune.instruction_eval_optimized", *sys.argv[1:]])])
    inherited["git"] = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))}
    inherited["data"]["source_manifest"] = str((REPO / reference.ROOT / "manifest.yaml").resolve())
    inherited["data"]["source_hashes"]["execution"] = digest(spec)
    inherited["model"]["model_or_adapter_hash"] = {"adapter": spec["adapter_files"], "base": spec["base_sha256"]}
    inherited["model"]["config"] = "config/execution.json"
    inherited["model"]["random_seed"] = list(reference.SEEDS)
    is_judge = spec.get("mode") == "judge"
    if is_judge:
        inherited["model"]["model_name"] = reference.JUDGE_MODEL
    inherited["evaluation"] = {"evaluator_commit": inherited["git"]["commit"],
        "judge_model": (reference.JUDGE_MODEL + " " + spec["judge_digest"]) if is_judge else "n/a: generation only",
        "judge_config": str((REPO / "experiments/EXP-20261108-009-instruction-judge-v3/config/judge_protocol.json").resolve())}
    inherited["environment"] = {"python_version": sys.version, "package_snapshot": "config/packages.txt", "hardware": platform.platform() + " " + gpu_snapshot()}
    inherited["outputs"] = {"raw": ["raw/batches/", "raw/generations.jsonl"], "metrics": ["metrics/paired_eval.json" if is_judge else "metrics/summary.json"], "warnings_and_failures": ["GPU feasibility unverified; batch2 sampling differs from batch1; benchmark outputs are not evaluation results"]}
    (root / "manifest.yaml").write_text(yaml.safe_dump(inherited, sort_keys=False), encoding="utf-8")
    (root / "notes.md").write_text("Isolated execution candidate. Atomic batch payloads are authoritative. See config/execution.json and metrics/. Prepared status is not a measured result; inspect completion/failure artifacts.\n", encoding="utf-8")
    # CLI validation is authoritative and does not import GPU libraries.
    subprocess.run([sys.executable, "-B", "-m", "project_pm", "check-manifest", str(root / "manifest.yaml")], check=True)


def run_generation(args, prompts):
    if not args.execute or not args.gpu_idle_confirmed:
        raise ValueError("inference requires --execute --gpu-idle-confirmed after explicit approval")
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Import Unsloth before transformers. Imports occur only beyond the GPU gate.
    from unsloth import FastLanguageModel
    import torch
    from transformers import AutoTokenizer, set_seed
    adapter = REPO / "host_finetune/output" / ("instruction_v2_" + args.arm)
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    cached = tokenize_prompts(prompts, tokenizer)
    if args.mode == "benchmark":
        measured = [{**p, "prompt_tokens": len(cached[p["id"]]["input_ids"])} for p in prompts]
        prompts = select_prompts(measured, True)
        cached = {p["id"]: cached[p["id"]] for p in prompts}
    batches = schedule(prompts, cached, args.arm, args.batch_size)
    spec = identity_spec(args, cached, batches)
    pins = json.loads((REPO / "experiments/EXP-20261108-006-instruction-readiness/config/pins.json").read_text(encoding="utf-8"))
    base_hash = reference.sha256_file(reference.BASE / "model.safetensors")
    if base_hash != pins["files"]["model.safetensors"]:
        raise ValueError("pinned base weights changed")
    spec["base_sha256"] = base_hash
    root = Path(args.run_dir).resolve()
    # Validate path before lock creation, never touch active output paths.
    if root.parent != (REPO / "experiments").resolve() or not root.name.startswith("EXP-") or root == (REPO / reference.ROOT).resolve():
        raise ValueError("requires a separate experiments/EXP-* directory")
    with exclusive_run(root):
        prepare_manifest(root, spec)
        identity = digest(spec)
        pending = [b for b in batches if load_batch(root / "raw/batches" / (b["batch_id"] + ".json"), identity, b) is None]
        if not pending:
            finalize_generation(root, batches, identity, args.mode, 0)
            print("All batch records already complete; no model loaded.", flush=True)
            return
        started = time.perf_counter()
        try:
            model, _ = FastLanguageModel.from_pretrained(model_name=str(reference.BASE), revision=reference.REVISION,
                max_seq_length=2048, dtype=None, load_in_4bit=True)
            model.load_adapter(str(adapter), adapter_name=args.arm)
            model.set_adapter(args.arm)
            FastLanguageModel.for_inference(model)
            eos = model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos)
            # Retain the reference pad token argument, even though it can be EOS.
            pad_id = tokenizer.eos_token_id
            tokenizer.padding_side = "left"
            load_seconds = time.perf_counter() - started
            for index, batch in enumerate(pending):
                start = time.perf_counter()
                set_seed(batch["seed"])
                encoded = {name: torch.tensor(values, dtype=torch.long, device=model.device)
                           for name, values in left_pad(batch["jobs"], pad_id).items()}
                width = encoded["input_ids"].shape[1]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                decode_start = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**encoded, max_new_tokens=batch["budget"], do_sample=True,
                        temperature=.7, top_p=.9, repetition_penalty=1.15, pad_token_id=pad_id)
                torch.cuda.synchronize()
                generation_seconds = time.perf_counter() - decode_start
                sequences = output[:, width:].cpu().tolist()
                rows = []
                for job, ids in zip(batch["jobs"], sequences):
                    ids, reason = trim_output(ids, eos, job["budget"])
                    if reason == "unexpected_short_output":
                        raise RuntimeError("unexpected early stop; inspect compatibility")
                    rows.append({**{k: job[k] for k in ("arm", "id", "group_id", "task", "seed", "prompt")},
                        "text": tokenizer.decode(ids, skip_special_tokens=True).strip(), "output_ids": ids,
                        "prompt_tokens": len(job["input_ids"]), "max_new_tokens": job["budget"],
                        "output_tokens": len(ids), "stop_reason": reason, "batch_id": batch["batch_id"]})
                payload = {"identity": identity, "batch_id": batch["batch_id"], "rows": rows,
                    "generation_seconds": generation_seconds, "wall_seconds": time.perf_counter() - start,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "device_snapshot": gpu_snapshot(), "timestamp": datetime.now(timezone.utc).isoformat(),
                    "cold_first_batch_in_process": index == 0, "model_load_seconds": load_seconds if index == 0 else 0}
                payload["output_tokens_per_second"] = sum(r["output_tokens"] for r in rows) / generation_seconds
                save_batch(root / "raw/batches" / (batch["batch_id"] + ".json"), payload)
                done = sum(len(b["jobs"]) for b in batches) - sum(len(b["jobs"]) for b in pending[index + 1:])
                print(json.dumps({"completed": done, "total": len(prompts) * 3, "batch": batch["batch_id"],
                    "task": rows[0]["task"], "seconds": payload["wall_seconds"], "tokens_per_second": payload["output_tokens_per_second"]}), flush=True)
                free, _ = torch.cuda.mem_get_info()
                if free < 1.5 * 1024**3:
                    raise RuntimeError("device free memory below proposed 1.5 GiB safety floor")
            finalize_generation(root, batches, identity, args.mode, time.perf_counter() - started)
        except Exception as exc:
            atomic_json(root / "metrics/failure.json", {"status": "failed", "error": repr(exc), "elapsed_seconds": time.perf_counter() - started,
                "compatibility": "No automatic fallback or retry; completed atomic batches retained."})
            finish_manifest(root, "failed_partial_outputs")
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "benchmark", "generate", "judge"))
    parser.add_argument("--arm", choices=("control", "independent"), default="control")
    parser.add_argument("--batch-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--run-dir")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--gpu-idle-confirmed", action="store_true")
    parser.add_argument("--generation-file", action="append")
    args = parser.parse_args(argv)
    if reference.sha256_file(reference.PROMPTS) != reference.PROMPT_SHA256:
        raise ValueError("frozen prompts changed")
    prompts = select_prompts(reference.load_jsonl(reference.PROMPTS), False)
    if args.mode == "plan":
        prompts = cpu_plan(prompts)
        print(json.dumps({"status": "CPU_PLAN_NO_INFERENCE", "version": VERSION,
            "prompts": [{k: p[k] for k in ("id", "task", "prompt_tokens", "max_new_tokens")} for p in prompts],
            "seeds": list(reference.SEEDS), "outputs_per_arm_per_mode": len(prompts) * 3,
            "modes": [1, 2], "judge": "unchanged v3; structural anonymity guard; no judge calls",
            "approval": "required before GPU execution; running evaluator must first release GPU"}, indent=2))
        return
    if not args.run_dir:
        parser.error("--run-dir required")
    if args.mode == "judge":
        run_judge(args, prompts)
    else:
        run_generation(args, prompts)


if __name__ == "__main__":
    main()
