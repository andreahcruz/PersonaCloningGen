"""One combined DPO plus chosen-only SFT run. Lambda is read from calibration."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, CHECKPOINT, PAIRS, PINNED, chunked_logprob, load, pack, use_cudnn_attention  # noqa: E402
from transformers import AutoTokenizer

CONTROL = ROOT / "experiments/EXP-20261126-007-dpo-full-document"
EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_FULL = "f1a35dc537a4cc9af84e7f1161f6622f04148a78bc5efbc070392a72229d94f3"
ORDER = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]
STEPS = 24
LR = 5e-6
LIMIT = 5137
SAVE_STEPS = {6, 12, 18, 24}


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
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024 ** 2), 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used, "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
        "system_ram_used_mib": round((status.ullTotalPhys - status.ullAvailPhys) / (1024 ** 2), 1),
    }


def capture(model) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().float().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }


def component_norms(model, row, margin: float, lam: float) -> dict:
    model.zero_grad(set_to_none=True)
    weight_c = -torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
    weight_r = torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
    (weight_c * chunked_logprob(model, row["chosen"])).backward()
    (weight_r * chunked_logprob(model, row["rejected"])).backward()
    dpo = capture(model)
    model.zero_grad(set_to_none=True)
    ((-lam / row["n_chosen"]) * chunked_logprob(model, row["chosen"])).backward()
    sft = capture(model)
    model.zero_grad(set_to_none=True)
    dpo_norm = sum(float(torch.sum(value * value)) for value in dpo.values()) ** 0.5
    sft_norm = sum(float(torch.sum(value * value)) for value in sft.values()) ** 0.5
    cosine = None
    if dpo_norm > 0 and sft_norm > 0:
        cosine = sum(float(torch.sum(dpo[name] * sft[name])) for name in dpo) / (dpo_norm * sft_norm)
    return {"dpo_grad_norm": dpo_norm, "weighted_sft_grad_norm": sft_norm, "gradient_cosine": cosine}


def main() -> None:
    calibration = json.loads((EXP / "metrics" / "calibration.json").read_text(encoding="utf-8"))
    lam = float(calibration["lambda_sft"])
    if lam <= 0 or not (lam == lam):
        raise SystemExit("lambda is not usable")
    use_cudnn_attention()
    full_before = dir_hash(CONTROL / "raw/full_5137/step_24/adapter")
    if full_before != EXPECTED_FULL or sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("a frozen adapter changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    found = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["id"] for row in found] != ORDER:
        raise SystemExit("pair order changed")
    packed = []
    for row in found:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        if chosen["truncated"] or rejected["truncated"] or not chosen["ends_with_eot"] or not rejected["ends_with_eot"]:
            raise SystemExit(f"{row['id']} lost an ending")
        packed.append({
            "id": row["id"], "chosen": chosen, "rejected": rejected,
            "n_chosen": chosen["tokens"] - chosen["prompt_len"],
            "n_rejected": rejected["tokens"] - rejected["prompt_len"],
        })
    model = load(tokenizer)
    refs = {}
    with torch.no_grad():
        for row in packed:
            refs[row["id"]] = {
                "chosen_logprob": float(chunked_logprob(model, row["chosen"])),
                "rejected_logprob": float(chunked_logprob(model, row["rejected"])),
            }
    with torch.no_grad():
        again = float(chunked_logprob(model, packed[0]["chosen"]))
    if abs(again - refs[packed[0]["id"]]["chosen_logprob"]) > 1e-4:
        raise SystemExit("policy and reference differ at initialization")
    (EXP / "metrics" / "references.json").write_text(json.dumps({"lambda_sft": lam, "pairs": refs}, indent=2) + "\n", encoding="utf-8")
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    start = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    log_path = EXP / "metrics" / "steps.jsonl"
    panel_path = EXP / "metrics" / "panel.jsonl"
    checkpoints = []

    def panel(step: int) -> None:
        model.eval()
        with torch.no_grad():
            for row in packed:
                chosen = float(chunked_logprob(model, row["chosen"]))
                rejected = float(chunked_logprob(model, row["rejected"]))
                ref = refs[row["id"]]
                item = {
                    "step": step, "id": row["id"],
                    "chosen_logprob": chosen, "rejected_logprob": rejected,
                    "chosen_delta": chosen - ref["chosen_logprob"],
                    "rejected_delta": rejected - ref["rejected_logprob"],
                    "chosen_per_token": chosen / row["n_chosen"],
                    "rejected_per_token": rejected / row["n_rejected"],
                    "n_chosen": row["n_chosen"], "n_rejected": row["n_rejected"],
                }
                with panel_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(item) + "\n")
        model.train()

    panel(0)
    started = time.perf_counter()
    for step_index in range(STEPS):
        step = step_index + 1
        row = packed[step_index % len(packed)]
        tick = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            policy_c = float(chunked_logprob(model, row["chosen"]))
            policy_r = float(chunked_logprob(model, row["rejected"]))
        ref = refs[row["id"]]
        delta_c = policy_c - ref["chosen_logprob"]
        delta_r = policy_r - ref["rejected_logprob"]
        margin = BETA * (delta_c - delta_r)
        dpo_loss = float(-F.logsigmoid(torch.tensor(margin)))
        sft_loss = -policy_c / row["n_chosen"]
        components = component_norms(model, row, margin, lam) if step in SAVE_STEPS else {}
        weight_c = -torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA - lam / row["n_chosen"]
        weight_r = torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
        (weight_c * chunked_logprob(model, row["chosen"])).backward()
        (weight_r * chunked_logprob(model, row["rejected"])).backward()
        finite = all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters() if parameter.requires_grad
        )
        grad_norm = torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        usage = resources()
        if usage["shared_mib"] > 0 or usage["nvidia_used_mib"] >= 16000:
            raise SystemExit(f"step {step} reached shared or near-full device memory")
        record = {
            "step": step, "pair_id": row["id"], "lambda_sft": lam,
            "dpo_loss": dpo_loss, "sft_loss": sft_loss, "combined_loss": dpo_loss + lam * sft_loss,
            "policy_chosen_logprob": policy_c, "policy_rejected_logprob": policy_r,
            "chosen_delta": delta_c, "rejected_delta": delta_r,
            "chosen_per_token_delta": delta_c / row["n_chosen"],
            "rejected_per_token_delta": delta_r / row["n_rejected"],
            "preference_margin": margin, "preference_accuracy": int(margin > 0),
            "n_chosen": row["n_chosen"], "n_rejected": row["n_rejected"],
            "grad_norm": float(grad_norm), "grad_finite": finite, "learning_rate": LR,
            "adapter_l1_from_init": sum(
                float((parameter.detach().float().cpu() - start[name]).abs().sum())
                for name, parameter in model.named_parameters() if name in start
            ),
            "step_seconds": round(time.perf_counter() - tick, 3),
            **components, **usage,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print("step", step, row["id"], round(dpo_loss, 4), round(sft_loss, 4), usage["nvidia_used_mib"], flush=True)
        if step in SAVE_STEPS:
            panel(step)
            adapter = EXP / "raw" / "combined" / f"step_{step:02d}" / "adapter"
            model.save_pretrained(adapter)
            optimizer_path = adapter.parent / "optimizer.pt"
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, optimizer_path)
            checkpoints.append({"step": step, "adapter_sha256": dir_hash(adapter), "optimizer_sha256": sha256_file(optimizer_path)})
            model.train()
            print("saved", checkpoints[-1]["adapter_sha256"][:12], flush=True)
    identity = {
        "lambda_sft": lam,
        "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == EXPECTED_CHECKPOINT,
        "full_document_adapter_untouched": dir_hash(CONTROL / "raw/full_5137/step_24/adapter") == full_before,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "checkpoints": checkpoints,
    }
    (EXP / "metrics" / "identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print("combined_training_complete", flush=True)


if __name__ == "__main__":
    main()
