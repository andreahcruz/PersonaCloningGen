"""Two-pass checkpoint-250 multitask DPO at the locked 5e-7 recipe."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, CHECKPOINT, PINNED, chunked_logprob, load, pack, use_cudnn_attention  # noqa: E402
from transformers import AutoTokenizer

EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
LR = 5e-7
LIMIT = 5137
PAIRS = 4000
STEPS = PAIRS * 2
SAVE_STEPS = {32, 1000, 2000, 4000, 8000}
PANEL_STEPS = {0, 4000, 8000}


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dir_hash(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def resources() -> dict:
    torch.cuda.synchronize()
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]

    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used, "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
    }


def main() -> None:
    use_cudnn_attention()
    lock = json.loads((ROOT / "research_campaign/DPO_EXTENSIVE_TRAINING_RECIPE_LOCK.json").read_text(encoding="utf-8"))
    if lock.get("learning_rate") != LR:
        raise SystemExit("recipe lock is not 5e-7")
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    order = json.loads((EXP / "metrics/pair_order.json").read_text(encoding="utf-8"))
    visits = order["pass_1"] + order["pass_2"]
    if len(visits) != STEPS or len(set(order["pass_1"])) != PAIRS:
        raise SystemExit("pair order is not two passes of 4000")
    found = [json.loads(line) for line in (EXP / "raw/pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(found) != PAIRS:
        raise SystemExit("frozen pair count is not 4000")
    by_id = {row["id"]: row for row in found}
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    packed = {}
    exposure = []
    for row in found:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        packed[row["id"]] = {
            "task_key": row["task_key"],
            "chosen_completion_tokens": chosen["tokens"] - chosen["prompt_len"],
            "rejected_completion_tokens": rejected["tokens"] - rejected["prompt_len"],
            "chosen_truncated": chosen["truncated"], "rejected_truncated": rejected["truncated"],
            "chosen_eot": chosen["ends_with_eot"], "rejected_eot": rejected["ends_with_eot"],
            "chosen": chosen, "rejected": rejected,
        }
        exposure.append({key: packed[row["id"]][key] for key in packed[row["id"]] if key not in {"chosen", "rejected"}})
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/token_exposure.json").write_text(json.dumps({
        "chosen_truncated": sum(row["chosen_truncated"] for row in exposure),
        "rejected_truncated": sum(row["rejected_truncated"] for row in exposure),
        "chosen_eot": sum(row["chosen_eot"] for row in exposure),
        "rejected_eot": sum(row["rejected_eot"] for row in exposure),
        "rows": exposure,
    }) + "\n", encoding="utf-8")
    log_path = EXP / "metrics/steps.jsonl"
    panel_path = EXP / "metrics/panel.jsonl"
    completed = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()] if log_path.exists() else []
    last_save = max((step for step in SAVE_STEPS if (EXP / f"raw/multitask/step_{step:04d}/adapter").exists()), default=0)
    if completed and completed[-1]["step"] != last_save:
        completed = [row for row in completed if row["step"] <= last_save]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in completed), encoding="utf-8")
    if last_save == STEPS:
        print("training_complete", flush=True)
        return
    ref_path = EXP / "metrics/references.json"
    model = load(tokenizer)
    if ref_path.exists():
        refs = json.loads(ref_path.read_text(encoding="utf-8"))
    else:
        model.eval()
        refs = {}
        started_ref = time.perf_counter()
        gap = 0.0
        with torch.no_grad():
            for index, row in enumerate(found):
                item = packed[row["id"]]
                refs[row["id"]] = {
                    "chosen_logprob": float(chunked_logprob(model, item["chosen"])),
                    "rejected_logprob": float(chunked_logprob(model, item["rejected"])),
                }
                if index < 8:
                    again = float(chunked_logprob(model, item["chosen"]))
                    gap = max(gap, abs(again - refs[row["id"]]["chosen_logprob"]))
                if index % 100 == 0:
                    print("ref", index, flush=True)
        if gap > 1e-4:
            raise SystemExit(f"policy and reference differ at initialization, gap {gap}")
        refs["__seconds__"] = round(time.perf_counter() - started_ref, 2)
        refs["__init_gap_first8__"] = gap
        ref_path.write_text(json.dumps(refs) + "\n", encoding="utf-8")
        print("references", refs["__seconds__"], "gap", gap, flush=True)
    if last_save:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        resume = EXP / "raw/multitask" / f"step_{last_save:04d}"
        set_peft_model_state_dict(model, load_file(resume / "adapter/adapter_model.safetensors"))
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
        optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=False)["optimizer"])
    else:
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    start = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    identity_path = EXP / "metrics/identity.json"
    checkpoints = json.loads(identity_path.read_text(encoding="utf-8")).get("checkpoints", []) if identity_path.exists() and last_save else []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def panel(step: int) -> None:
        model.eval()
        with torch.no_grad(), panel_path.open("a", encoding="utf-8") as handle:
            for index, row in enumerate(found):
                item = packed[row["id"]]
                chosen = float(chunked_logprob(model, item["chosen"]))
                rejected = float(chunked_logprob(model, item["rejected"]))
                ref = refs[row["id"]]
                handle.write(json.dumps({
                    "step": step, "id": row["id"], "task_key": item["task_key"],
                    "chosen_delta": chosen - ref["chosen_logprob"], "rejected_delta": rejected - ref["rejected_logprob"],
                    "chosen_per_token": chosen / item["chosen_completion_tokens"],
                    "rejected_per_token": rejected / item["rejected_completion_tokens"],
                }) + "\n")
                if index % 200 == 0:
                    print("panel", step, index, flush=True)
        model.train()

    if last_save == 0:
        panel(0)
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for step_index in range(last_save, STEPS):
        step = step_index + 1
        pair_id = visits[step_index]
        row = packed[pair_id]
        tick = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            policy_chosen = float(chunked_logprob(model, row["chosen"]))
            policy_rejected = float(chunked_logprob(model, row["rejected"]))
        ref = refs[pair_id]
        margin = BETA * ((policy_chosen - ref["chosen_logprob"]) - (policy_rejected - ref["rejected_logprob"]))
        weight_chosen = -torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
        weight_rejected = torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
        (weight_chosen * chunked_logprob(model, row["chosen"])).backward()
        (weight_rejected * chunked_logprob(model, row["rejected"])).backward()
        finite = all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in trainable)
        if not finite:
            raise SystemExit(f"non-finite gradient at step {step}")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        before = [parameter.detach().clone() for parameter in trainable]
        optimizer.step()
        update_norm = float(torch.sqrt(sum((parameter.detach() - prior).float().pow(2).sum() for parameter, prior in zip(trainable, before))))
        del before
        optimizer.zero_grad(set_to_none=True)
        usage = resources()
        if usage["shared_mib"] > 0 or usage["nvidia_used_mib"] >= 16000:
            raise SystemExit(f"step {step} reached shared or near-full device memory")
        record = {
            "step": step, "pair_id": pair_id, "task_key": row["task_key"], "pass": 1 if step <= PAIRS else 2, "first_visit": step <= PAIRS,
            "pre_update_loss": float(-torch.nn.functional.logsigmoid(torch.tensor(margin))),
            "pre_update_margin": margin, "grad_norm": grad_norm, "update_norm": update_norm, "grad_finite": finite,
            "chosen_delta": policy_chosen - ref["chosen_logprob"], "rejected_delta": policy_rejected - ref["rejected_logprob"],
            "chosen_per_token": policy_chosen / row["chosen_completion_tokens"],
            "rejected_per_token": policy_rejected / row["rejected_completion_tokens"],
            "supervised_tokens": row["chosen_completion_tokens"] + row["rejected_completion_tokens"],
            "adapter_l1_from_init": sum(float((parameter.detach().float().cpu() - start[name]).abs().sum()) for name, parameter in model.named_parameters() if name in start),
            "step_seconds": round(time.perf_counter() - tick, 3), **usage,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0 or step in SAVE_STEPS:
            print("step", step, round(record["pre_update_loss"], 4), round(margin, 3), round(update_norm, 5), usage["nvidia_used_mib"], flush=True)
        if step in PANEL_STEPS and step != 0:
            panel(step)
        if step in SAVE_STEPS:
            directory = EXP / "raw/multitask" / f"step_{step:04d}"
            adapter = directory / "adapter"
            model.save_pretrained(adapter)
            optimizer_path = directory / "optimizer.pt"
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, optimizer_path)
            point = {"step": step, "adapter_sha256": dir_hash(adapter), "optimizer_sha256": sha256_file(optimizer_path)}
            checkpoints.append(point)
            identity_path.write_text(json.dumps({
                "learning_rate": LR, "steps_expected": STEPS, "steps_completed": step,
                "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == EXPECTED,
                "elapsed_seconds": round(time.perf_counter() - started, 1), "checkpoints": checkpoints,
            }, indent=2) + "\n", encoding="utf-8")
            model.train()
            print("saved", step, point["adapter_sha256"][:12], flush=True)
    print("training_complete", flush=True)


if __name__ == "__main__":
    main()
