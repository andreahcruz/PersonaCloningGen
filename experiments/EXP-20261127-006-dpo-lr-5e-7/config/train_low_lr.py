"""128-pair DPO at learning rate 5e-7. Pairs and order are the frozen 5e-6 run."""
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
PRIOR = ROOT / "experiments/EXP-20261127-005-dpo-scale-128"
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, CHECKPOINT, PINNED, chunked_logprob, load, pack, use_cudnn_attention  # noqa: E402
from transformers import AutoTokenizer

EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
STEPS = 256
LR = 5e-7
LIMIT = 5137
SAVE_STEPS = {6, 12, 32, 64, 128, 192, 256}
PANEL_STEPS = {0, 6, 32, 128, 256}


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


def adam_moment(optimizer) -> dict:
    total = 0.0
    count = 0
    for slot in optimizer.state.values():
        moment = slot.get("exp_avg")
        if moment is not None:
            total += float(moment.detach().float().pow(2).sum())
            count += moment.numel()
    return {"adam_exp_avg_l2": round(total ** 0.5, 6), "adam_exp_avg_rms": round((total / count) ** 0.5, 10) if count else None}


def main() -> None:
    use_cudnn_attention()
    if not (ROOT / "research_campaign/DPO_OPTIMIZATION_INTENSITY_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    order = json.loads((PRIOR / "metrics/pair_order.json").read_text(encoding="utf-8"))
    visits = order["pass_1"] + order["pass_2"]
    if len(visits) != STEPS:
        raise SystemExit("pair order is not 256 steps")
    found = [json.loads(line) for line in (PRIOR / "raw/pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["id"]: row for row in found}
    if set(by_id) != set(order["pass_1"]):
        raise SystemExit("frozen pairs do not match the pair order")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    packed = {}
    for row in found:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        packed[row["id"]] = {
            "chosen_completion_tokens": chosen["tokens"] - chosen["prompt_len"],
            "rejected_completion_tokens": rejected["tokens"] - rejected["prompt_len"],
            "chosen": chosen, "rejected": rejected,
        }
    prior_refs = json.loads((PRIOR / "metrics/references.json").read_text(encoding="utf-8"))
    refs = {key: value for key, value in prior_refs.items() if key != "__seconds__"}
    log_path = EXP / "metrics/steps.jsonl"
    panel_path = EXP / "metrics/panel.jsonl"
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    completed = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()] if log_path.exists() else []
    last_save = max((step for step in SAVE_STEPS if (EXP / "raw/low_lr/step_{:03d}/adapter".format(step)).exists()), default=0)
    if completed and completed[-1]["step"] != last_save:
        completed = [row for row in completed if row["step"] <= last_save]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in completed), encoding="utf-8")
    if last_save == STEPS:
        print("training_complete", flush=True)
        return
    model = load(tokenizer)
    if last_save:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        resume = EXP / "raw/low_lr" / f"step_{last_save:03d}"
        set_peft_model_state_dict(model, load_file(resume / "adapter/adapter_model.safetensors"))
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
        optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=False)["optimizer"])
    else:
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
        model.eval()
        gap = 0.0
        with torch.no_grad():
            for row in found:
                value = float(chunked_logprob(model, packed[row["id"]]["chosen"]))
                gap = max(gap, abs(value - refs[row["id"]]["chosen_logprob"]))
        if gap > 1e-4:
            raise SystemExit(f"reference cache does not match this policy, gap {gap}")
        (EXP / "metrics/reference_gap.json").write_text(json.dumps({"max_chosen_abs_gap": gap}) + "\n", encoding="utf-8")
    start = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    checkpoints = []
    identity_path = EXP / "metrics/identity.json"
    if identity_path.exists() and last_save:
        checkpoints = json.loads(identity_path.read_text(encoding="utf-8")).get("checkpoints", [])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def panel(step: int) -> None:
        model.eval()
        seen = set(visits[:step])
        with torch.no_grad(), panel_path.open("a", encoding="utf-8") as handle:
            for row in found:
                item = packed[row["id"]]
                chosen = float(chunked_logprob(model, item["chosen"]))
                rejected = float(chunked_logprob(model, item["rejected"]))
                ref = refs[row["id"]]
                handle.write(json.dumps({
                    "step": step, "id": row["id"], "visited": row["id"] in seen,
                    "chosen_delta": chosen - ref["chosen_logprob"], "rejected_delta": rejected - ref["rejected_logprob"],
                    "chosen_per_token": chosen / item["chosen_completion_tokens"],
                    "rejected_per_token": rejected / item["rejected_completion_tokens"],
                }) + "\n")
        model.train()
        print("panel", step, flush=True)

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
        with torch.no_grad():
            post_chosen = float(chunked_logprob(model, row["chosen"]))
            post_rejected = float(chunked_logprob(model, row["rejected"]))
        post_margin = BETA * ((post_chosen - ref["chosen_logprob"]) - (post_rejected - ref["rejected_logprob"]))
        usage = resources()
        if usage["shared_mib"] > 0 or usage["nvidia_used_mib"] >= 16000:
            raise SystemExit(f"step {step} reached shared or near-full device memory")
        record = {
            "step": step, "pair_id": pair_id, "pass": 1 if step <= 128 else 2, "first_visit": step <= 128,
            "pre_update_loss": float(-torch.nn.functional.logsigmoid(torch.tensor(margin))),
            "post_update_loss": float(-torch.nn.functional.logsigmoid(torch.tensor(post_margin))),
            "pre_update_margin": margin, "post_update_margin": post_margin,
            "chosen_delta": policy_chosen - ref["chosen_logprob"], "rejected_delta": policy_rejected - ref["rejected_logprob"],
            "post_chosen_delta": post_chosen - ref["chosen_logprob"], "post_rejected_delta": post_rejected - ref["rejected_logprob"],
            "chosen_per_token": policy_chosen / row["chosen_completion_tokens"],
            "rejected_per_token": policy_rejected / row["rejected_completion_tokens"],
            "grad_norm": grad_norm, "update_norm": update_norm, "grad_finite": finite,
            "adapter_l1_from_init": sum(float((parameter.detach().float().cpu() - start[name]).abs().sum()) for name, parameter in model.named_parameters() if name in start),
            "supervised_tokens": row["chosen_completion_tokens"] + row["rejected_completion_tokens"],
            "step_seconds": round(time.perf_counter() - tick, 3), **usage,
        }
        if step in SAVE_STEPS:
            record.update(adam_moment(optimizer))
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 16 == 0 or step in SAVE_STEPS:
            print("step", step, round(record["pre_update_loss"], 4), round(margin, 3), round(update_norm, 5), usage["nvidia_used_mib"], flush=True)
        if step in PANEL_STEPS:
            panel(step)
        if step in SAVE_STEPS:
            directory = EXP / "raw/low_lr" / f"step_{step:03d}"
            adapter = directory / "adapter"
            model.save_pretrained(adapter)
            optimizer_path = directory / "optimizer.pt"
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, optimizer_path)
            point = {"step": step, "adapter_sha256": dir_hash(adapter), "optimizer_sha256": sha256_file(optimizer_path)}
            checkpoints.append(point)
            identity_path.write_text(json.dumps({
                "learning_rate": LR, "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == EXPECTED,
                "steps_completed": step, "elapsed_seconds": round(time.perf_counter() - started, 1), "checkpoints": checkpoints,
            }, indent=2) + "\n", encoding="utf-8")
            model.train()
            print("saved", step, point["adapter_sha256"][:12], flush=True)
    print("training_complete", flush=True)


if __name__ == "__main__":
    main()
