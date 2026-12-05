"""One 256-step standard DPO run on the frozen 128 pairs."""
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

EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
STEPS = 256
LR = 5e-6
LIMIT = 5137
SAVE_STEPS = {32, 64, 128, 192, 256}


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


def chat(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
    )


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
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used,
        "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
    }


def save_point(model, optimizer, directory: Path, step: int) -> dict:
    adapter = directory / "adapter"
    model.save_pretrained(adapter)
    optimizer_path = directory / "optimizer.pt"
    torch.save({"step": step, "optimizer": optimizer.state_dict()}, optimizer_path)
    return {"step": step, "adapter_sha256": dir_hash(adapter), "optimizer_sha256": sha256_file(optimizer_path)}


def main() -> None:
    use_cudnn_attention()
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed")
    order = json.loads((EXP / "metrics" / "pair_order.json").read_text(encoding="utf-8"))
    visits = order["pass_1"] + order["pass_2"]
    if len(visits) != STEPS or len(set(order["pass_1"])) != 128:
        raise SystemExit("pair order is not two passes of 128")
    found = [json.loads(line) for line in (EXP / "raw" / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["id"]: row for row in found}
    if set(by_id) != set(order["pass_1"]):
        raise SystemExit("frozen pairs do not match the pair order")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    packed = {}
    exposure = []
    for row in found:
        prompt = chat(tokenizer, row["prompt"])
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        packed[row["id"]] = {
            "id": row["id"],
            "chosen_completion_tokens": chosen["tokens"] - chosen["prompt_len"],
            "rejected_completion_tokens": rejected["tokens"] - rejected["prompt_len"],
            "chosen_truncated": chosen["truncated"],
            "rejected_truncated": rejected["truncated"],
            "chosen_eot": chosen["ends_with_eot"],
            "rejected_eot": rejected["ends_with_eot"],
            "chosen": chosen,
            "rejected": rejected,
        }
        exposure.append({key: packed[row["id"]][key] for key in packed[row["id"]] if key not in {"chosen", "rejected"}})
    (EXP / "metrics" / "token_exposure.json").write_text(json.dumps(exposure, indent=2) + "\n", encoding="utf-8")
    ref_path = EXP / "metrics" / "references.json"
    if ref_path.exists():
        refs = json.loads(ref_path.read_text(encoding="utf-8"))
    else:
        model = load(tokenizer)
        model.eval()
        started = time.perf_counter()
        refs = {}
        with torch.no_grad():
            for row in found:
                item = packed[row["id"]]
                refs[row["id"]] = {
                    "chosen_logprob": float(chunked_logprob(model, item["chosen"])),
                    "rejected_logprob": float(chunked_logprob(model, item["rejected"])),
                }
                with torch.no_grad():
                    again = float(chunked_logprob(model, item["chosen"]))
                if abs(again - refs[row["id"]]["chosen_logprob"]) > 1e-4:
                    raise SystemExit(f"policy and reference differ at initialization for {row['id']}")
        refs["__seconds__"] = round(time.perf_counter() - started, 2)
        ref_path.write_text(json.dumps(refs) + "\n", encoding="utf-8")
        del model
        torch.cuda.empty_cache()
    log_path = EXP / "metrics" / "steps.jsonl"
    panel_path = EXP / "metrics" / "panel.jsonl"
    completed = []
    if log_path.exists():
        completed = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    last_save = max((step for step in SAVE_STEPS if (EXP / "raw" / "scale128" / f"step_{step:03d}" / "adapter").exists()), default=0)
    if completed and completed[-1]["step"] != last_save:
        completed = [row for row in completed if row["step"] <= last_save]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in completed), encoding="utf-8")
    start_step = last_save
    if start_step == STEPS:
        print("training_complete", flush=True)
        return
    model = load(tokenizer)
    if start_step:
        resume = EXP / "raw" / "scale128" / f"step_{start_step:03d}"
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(resume / "adapter" / "adapter_model.safetensors"))
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
        state = torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
    else:
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    start = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    checkpoints = []
    identity_path = EXP / "metrics" / "identity.json"
    if identity_path.exists() and start_step:
        checkpoints = json.loads(identity_path.read_text(encoding="utf-8")).get("checkpoints", [])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def panel(step: int) -> None:
        model.eval()
        with torch.no_grad():
            positive = 0
            with panel_path.open("a", encoding="utf-8") as handle:
                for row in found:
                    item = packed[row["id"]]
                    chosen = float(chunked_logprob(model, item["chosen"]))
                    rejected = float(chunked_logprob(model, item["rejected"]))
                    ref = refs[row["id"]]
                    chosen_delta = chosen - ref["chosen_logprob"]
                    rejected_delta = rejected - ref["rejected_logprob"]
                    positive += int(chosen_delta > rejected_delta)
                    handle.write(json.dumps({
                        "step": step, "id": row["id"],
                        "chosen_logprob": chosen, "rejected_logprob": rejected,
                        "chosen_delta": chosen_delta, "rejected_delta": rejected_delta,
                        "chosen_per_token": chosen / item["chosen_completion_tokens"],
                        "rejected_per_token": rejected / item["rejected_completion_tokens"],
                    }) + "\n")
            print("panel", step, "accuracy", positive, "/", len(found), flush=True)
        model.train()

    if start_step == 0:
        panel(0)
    model.train()
    for step_index in range(start_step, STEPS):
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
        finite = all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.requires_grad)
        if not finite:
            raise SystemExit(f"non-finite gradient at step {step}")
        grad_norm = torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        usage = resources()
        if usage["shared_mib"] > 0 or usage["nvidia_used_mib"] >= 16000:
            raise SystemExit(f"step {step} reached shared or near-full device memory")
        record = {
            "step": step, "pair_id": pair_id, "pass": 1 if step <= 128 else 2,
            "first_visit": step <= 128,
            "loss": float(-torch.nn.functional.logsigmoid(torch.tensor(margin))),
            "policy_chosen_logprob": policy_chosen,
            "policy_rejected_logprob": policy_rejected,
            "chosen_delta": policy_chosen - ref["chosen_logprob"],
            "rejected_delta": policy_rejected - ref["rejected_logprob"],
            "chosen_per_token": policy_chosen / row["chosen_completion_tokens"],
            "rejected_per_token": policy_rejected / row["rejected_completion_tokens"],
            "preference_margin": margin,
            "preference_accuracy": int(margin > 0),
            "grad_norm": float(grad_norm),
            "grad_finite": finite,
            "supervised_tokens": row["chosen_completion_tokens"] + row["rejected_completion_tokens"],
            "adapter_l1_from_init": sum(float((parameter.detach().float().cpu() - start[name]).abs().sum()) for name, parameter in model.named_parameters() if name in start),
            "step_seconds": round(time.perf_counter() - tick, 3),
            **usage,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 16 == 0 or step in SAVE_STEPS:
            print("step", step, round(record["loss"], 4), round(margin, 3), usage["nvidia_used_mib"], flush=True)
        if step in SAVE_STEPS:
            panel(step)
            point = save_point(model, optimizer, EXP / "raw" / "scale128" / f"step_{step:03d}", step)
            checkpoints.append(point)
            identity = {
                "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == EXPECTED_CHECKPOINT,
                "steps_expected": STEPS,
                "steps_completed": step,
                "elapsed_seconds": round(time.perf_counter() - started, 1),
                "checkpoints": checkpoints,
                "objective": "sequence-summed DPO",
                "lambda_sft": 0,
                "length_normalization": False,
            }
            identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
            model.train()
            print("saved", step, point["adapter_sha256"][:12], flush=True)
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed during training")
    print("training_complete", flush=True)


if __name__ == "__main__":
    main()
