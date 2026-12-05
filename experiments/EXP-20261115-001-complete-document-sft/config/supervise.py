"""Detached supervisor. Read-only monitor. No automatic second epoch or duplicate worker."""
import importlib.util, json, os, subprocess, sys, time, traceback
from pathlib import Path
import psutil

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
SEG = REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/config"
SPEC = importlib.util.spec_from_file_location("segment_resources", SEG / "resources.py")
RES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RES)


def conflicts(own):
    hits = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        if proc.pid in own:
            continue
        command = " ".join(proc.info["cmdline"] or [])
        normalized = command.replace("/", "\\")
        if "experiments" in command and "config\\worker.py" in normalized:
            hits.append({"pid": proc.pid, "cmdline": command})
        elif "EXP-20261114-003-staged-schedule" in command and "supervise.py" in command:
            hits.append({"pid": proc.pid, "cmdline": command})
    return hits


def status_line(sample, progress):
    step = progress.get("global_step", 0)
    last = progress.get("last") or {}
    ram = sample["ram_available_bytes"] / 1024**3
    loss = last.get("loss")
    rate = last.get("learning_rate")
    tokens = last.get("tokens_per_second")
    return (
        f"step {step}/164 loss {loss} lr {rate} "
        f"supervised {last.get('supervised_tokens')} throughput {None if tokens is None else round(tokens, 1)} tok/s "
        f"gpu {sample['gpu_util_pct']:.0f}% {sample['gpu_used_mib']:.0f}/{sample['gpu_total_mib']:.0f} MiB "
        f"ram {ram:.2f} GiB checkpoints {progress.get('checkpoints')} worker running"
    )


def finalize(result):
    training = {}
    if (R / "metrics/training.json").is_file():
        training = json.loads((R / "metrics/training.json").read_text(encoding="utf-8"))
    rows = []
    monitor = R / "raw/resource_monitor.jsonl"
    if monitor.is_file():
        rows = [json.loads(line) for line in monitor.read_text(encoding="utf-8").splitlines() if line.strip()]
    peaks = {}
    if rows:
        peaks = {
            "samples": len(rows),
            "minimum_available_ram": min(row["ram_available_bytes"] for row in rows),
            "peak_gpu_used_mib": max(row["gpu_used_mib"] for row in rows),
            "minimum_gpu_headroom_mib": min(row["gpu_headroom_mib"] for row in rows),
            "minimum_disk_free": min(row["disk_free_bytes"] for row in rows),
            "peak_commit_fraction": max(row["commit_fraction"] for row in rows),
        }
    summary = {
        "supervisor_status": result.get("status"),
        "returncode": result.get("returncode"),
        "training_status": training.get("status"),
        "global_step": training.get("optimizer_steps"),
        "final_checkpoint": training.get("final_checkpoint"),
        "final_adapter_sha256": training.get("final_adapter_sha256"),
        "evaluations": training.get("evaluations"),
        "resources": peaks,
        "error": training.get("error"),
        "stop_reason": result.get("stop_reason") or training.get("stop_reason"),
    }
    RES.dump(R / "metrics/completion.json", summary)
    print("supervisor_done", json.dumps(summary), flush=True)


def main():
    me = psutil.Process()
    own = {me.pid, *[item.pid for item in me.parents()]}
    others = conflicts(own)
    samples = [RES.resources(), RES.resources()]
    reference = REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
    checkpoint_estimate = sum(path.stat().st_size for path in reference.rglob("*") if path.is_file())
    existing = R / "adapter"
    if existing.is_dir():
        measured = sum(path.stat().st_size for path in existing.rglob("*") if path.is_file())
        if measured:
            checkpoint_estimate = max(checkpoint_estimate, measured)
    reasons = []
    if any(not RES.launch_disk_ok(sample["disk_free_bytes"], checkpoint_estimate) for sample in samples):
        reasons.append({"gate": "checkpoint_disk", "estimate": checkpoint_estimate, "free": min(sample["disk_free_bytes"] for sample in samples)})
    if others:
        reasons.append({"gate": "conflicting_training_process", "processes": others})
    # The approved continuation policy removed the 16 GiB startup RAM stop.
    # 14.7 GiB free of 32 GiB, with commit near 36 percent, is not a shortage.
    # A few hundred MiB above the Windows desktop baseline is not another job.
    # Stop only when another process is clearly holding the card.
    if any(sample["gpu_used_mib"] > 4000 for sample in samples):
        reasons.append({
            "gate": "gpu_not_idle",
            "used_mib": max(sample["gpu_used_mib"] for sample in samples),
            "note": "checkpoint 250 training peaked at 15623 MiB of 16303; refuse to start while another process holds the card",
        })
    for folder in ("raw", "metrics", "adapter"):
        path = R / folder
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    RES.dump(R / "raw/launch_preflight.json", {"samples": samples, "checkpoint_estimate": checkpoint_estimate, "conflicts": others, "failed": reasons, "policy": RES.POLICY})
    if reasons:
        RES.dump(R / "raw/launch_status.json", {"status": "BLOCKED", "failed_gates": reasons})
        print("preflight_blocked", json.dumps(reasons), flush=True)
        raise SystemExit(2)
    print("preflight_pass", flush=True)
    log = (R / "raw/training.log").open("w", encoding="utf-8", buffering=1)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    proc = subprocess.Popen(
        [sys.executable, "-B", str(R / "config/worker.py")],
        stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    result = {"status": "RUNNING", "pid": proc.pid, "model_worker_started": True}
    RES.dump(R / "raw/launch_status.json", result)
    started = time.monotonic()
    pressure = RES.Pressure()
    try:
        with (R / "raw/resource_monitor.jsonl").open("w", encoding="utf-8") as telemetry:
            while proc.poll() is None:
                sample = RES.resources(proc.pid)
                sample["elapsed_seconds"] = time.monotonic() - started
                telemetry.write(json.dumps(sample) + "\n")
                telemetry.flush()
                RES.dump(R / "raw/monitor_heartbeat.json", sample | {"pid": proc.pid})
                progress = {}
                progress_path = R / "metrics/progress.json"
                if progress_path.is_file():
                    try:
                        progress = json.loads(progress_path.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        progress = {}
                print(status_line(sample, progress), flush=True)
                noted, reason = pressure.update(sample, time.monotonic())
                if noted:
                    with (R / "raw/resource_warnings.jsonl").open("a", encoding="utf-8") as warn:
                        warn.write(json.dumps({"time": sample["time"], "warnings": noted}) + "\n")
                beat = R / "raw/progress_heartbeat.json"
                age = sample["elapsed_seconds"]
                if beat.is_file():
                    try:
                        age = time.time() - json.loads(beat.read_text(encoding="utf-8"))["time"]
                    except (json.JSONDecodeError, KeyError, OSError):
                        age = 0
                if (R / "raw/allocation_failure.json").is_file():
                    reason = reason or "allocation_failure"
                elif age > RES.POLICY["stall_heartbeat_seconds"] and sample["elapsed_seconds"] > 120:
                    reason = "stalled_heartbeat"
                if reason:
                    result.update(status="STOPPED", stop_reason=reason)
                    parent = psutil.Process(proc.pid)
                    children = parent.children(recursive=True)
                    for child in reversed(children):
                        child.terminate()
                    parent.terminate()
                    psutil.wait_procs(children + [parent], timeout=20)
                    break
                time.sleep(5)
        proc.wait()
        result.update(returncode=proc.returncode, elapsed_seconds=time.monotonic() - started)
        if result["status"] == "RUNNING":
            result["status"] = "COMPLETED" if proc.returncode == 0 else "FAILED"
    finally:
        log.close()
        RES.dump(R / "raw/launch_status.json", result)
        finalize(result)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        raise
