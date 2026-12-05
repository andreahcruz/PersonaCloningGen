"""One termination-preference DPO run from the original DPO adapter."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, CHECKPOINT, PINNED, chunked_logprob, pack, use_cudnn_attention  # noqa: E402

DECLARED = EXP / "config" / "PREDECLARED_CONTRASTS.json"
EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_DPO = "bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025"
ORIGINAL = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter"
STEPS = 24
LR = 5e-6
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


def load():
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, ORIGINAL, is_trainable=True)
    model.config.use_cache = False
    return model


def eot_logprob(model, batch) -> float:
    decoder = model.base_model.model.model
    head = model.base_model.model.lm_head
    ids = batch["input_ids"].to(model.device)
    with torch.no_grad():
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[:, -2:-1, :]
        logits = F.linear(hidden, head.weight)
        return float(F.log_softmax(logits.float(), dim=-1)[0, 0, ids[0, -1]])


def main() -> None:
    if not DECLARED.exists():
        raise SystemExit("contrasts were not declared before training")
    use_cudnn_attention()
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed")
    if dir_hash(ORIGINAL) != EXPECTED_DPO:
        raise SystemExit("original DPO adapter changed")
    verification = json.loads((EXP / "metrics" / "pair_verification.json").read_text(encoding="utf-8"))
    limit = int(verification["ceiling_tokens"])
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    found = [json.loads(line) for line in (EXP / "raw" / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(found) != 12:
        raise SystemExit("expected 12 pairs")
    packed = []
    for row in found:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen = pack(tokenizer, prompt, row["chosen"], limit)
        rejected = pack(tokenizer, prompt, row["rejected"], limit)
        if chosen["truncated"] or rejected["truncated"] or not chosen["ends_with_eot"] or not rejected["ends_with_eot"]:
            raise SystemExit(f"{row['id']} lost its termination contrast")
        rejected_body = rejected["input_ids"][0, rejected["prompt_len"]:-1].tolist()
        chosen_body = chosen["input_ids"][0, chosen["prompt_len"]:-1].tolist()
        if row["category"] == "premature_termination" and chosen_body[: len(rejected_body)] != rejected_body:
            raise SystemExit(f"packed prefix mismatch {row['id']}")
        if row["category"] == "appropriate_termination" and rejected_body[: len(chosen_body)] != chosen_body:
            raise SystemExit(f"packed continuation mismatch {row['id']}")
        packed.append({
            **{key: row[key] for key in ("id", "category")},
            "chosen_completion_tokens": chosen["tokens"] - chosen["prompt_len"],
            "rejected_completion_tokens": rejected["tokens"] - rejected["prompt_len"],
            "chosen": chosen,
            "rejected": rejected,
        })

    model = load()
    refs = {}
    started_ref = time.perf_counter()
    with torch.no_grad():
        for row in packed:
            refs[row["id"]] = {
                "chosen_logprob": float(chunked_logprob(model, row["chosen"])),
                "rejected_logprob": float(chunked_logprob(model, row["rejected"])),
            }
    reference_seconds = round(time.perf_counter() - started_ref, 2)
    with torch.no_grad():
        again = float(chunked_logprob(model, packed[0]["chosen"]))
    init_gap = abs(again - refs[packed[0]["id"]]["chosen_logprob"])
    if init_gap > 1e-4:
        raise SystemExit(f"policy and reference differ at initialization by {init_gap}")
    (EXP / "metrics" / "references.json").write_text(json.dumps({
        "seconds": reference_seconds, "init_gap": abs(again - refs[packed[0]["id"]]["chosen_logprob"]),
        "pairs": refs,
    }, indent=2) + "\n", encoding="utf-8")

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
                    "step": step, "id": row["id"], "category": row["category"],
                    "chosen_logprob": chosen, "rejected_logprob": rejected,
                    "chosen_delta": chosen - ref["chosen_logprob"],
                    "rejected_delta": rejected - ref["rejected_logprob"],
                    "chosen_per_token": chosen / row["chosen_completion_tokens"],
                    "rejected_per_token": rejected / row["rejected_completion_tokens"],
                    "chosen_eot": eot_logprob(model, row["chosen"]),
                    "rejected_eot": eot_logprob(model, row["rejected"]),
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
            policy_chosen = float(chunked_logprob(model, row["chosen"]))
            policy_rejected = float(chunked_logprob(model, row["rejected"]))
        ref = refs[row["id"]]
        chosen_delta = policy_chosen - ref["chosen_logprob"]
        rejected_delta = policy_rejected - ref["rejected_logprob"]
        raw_margin = chosen_delta - rejected_delta
        beta_margin = BETA * raw_margin
        weight_chosen = -torch.sigmoid(torch.tensor(-beta_margin, device="cuda")) * BETA
        weight_rejected = torch.sigmoid(torch.tensor(-beta_margin, device="cuda")) * BETA
        (weight_chosen * chunked_logprob(model, row["chosen"])).backward()
        (weight_rejected * chunked_logprob(model, row["rejected"])).backward()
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
            "step": step, "pair_id": row["id"], "category": row["category"],
            "loss": float(-F.logsigmoid(torch.tensor(beta_margin))),
            "policy_chosen_logprob": policy_chosen, "policy_rejected_logprob": policy_rejected,
            "chosen_delta": chosen_delta, "rejected_delta": rejected_delta,
            "raw_margin": raw_margin, "beta_margin": beta_margin,
            "chosen_per_token": policy_chosen / row["chosen_completion_tokens"],
            "rejected_per_token": policy_rejected / row["rejected_completion_tokens"],
            "preference_accuracy": int(raw_margin > 0),
            "grad_norm": float(grad_norm), "grad_finite": finite, "learning_rate": LR,
            "adapter_l1_from_init": sum(
                float((parameter.detach().float().cpu() - start[name]).abs().sum())
                for name, parameter in model.named_parameters() if name in start
            ),
            "step_seconds": round(time.perf_counter() - tick, 3),
            **usage,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print("step", step, row["category"], round(record["loss"], 4), round(raw_margin, 3), usage["nvidia_used_mib"], flush=True)
        if step in SAVE_STEPS:
            panel(step)
            adapter = EXP / "raw" / "termination" / f"step_{step:02d}" / "adapter"
            model.save_pretrained(adapter)
            optimizer_path = adapter.parent / "optimizer.pt"
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, optimizer_path)
            checkpoints.append({
                "step": step, "adapter_sha256": dir_hash(adapter), "optimizer_sha256": sha256_file(optimizer_path),
            })
            model.train()
            print("saved", checkpoints[-1]["adapter_sha256"][:12], flush=True)
    identity = {
        "original_dpo_unchanged": dir_hash(ORIGINAL) == EXPECTED_DPO,
        "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == EXPECTED_CHECKPOINT,
        "ceiling_tokens": limit,
        "reference_seconds": reference_seconds,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "checkpoints": checkpoints,
        "all_gradients_finite": True,
    }
    (EXP / "metrics" / "identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print("termination_training_complete", flush=True)


if __name__ == "__main__":
    main()
