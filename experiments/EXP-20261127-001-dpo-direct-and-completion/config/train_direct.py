"""Direct DPO from a fresh LoRA on unmodified Llama. Checkpoint 250 is not loaded."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, CHECKPOINT, PAIRS, PINNED, chunked_logprob, pack, use_cudnn_attention  # noqa: E402

DECLARED = json.loads((EXP / "config" / "DECLARED_BEFORE_JUDGMENT.json").read_text(encoding="utf-8"))
INIT_SEED = int(DECLARED["init_seed"])
EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_DPO = "bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025"
ORIGINAL_DPO = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter"
LIMIT = 896
STEPS = 24
LR = 5e-6
SAVE_STEPS = {6, 12, 18, 24}
ORDER = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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
        "nvidia_used_mib": used,
        "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
        "system_ram_used_mib": round((status.ullTotalPhys - status.ullAvailPhys) / (1024 ** 2), 1),
    }


def fresh():
    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
        target_modules=TARGETS, task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    return model


def b_max(model) -> float:
    values = [float(parameter.detach().abs().max()) for name, parameter in model.named_parameters() if "lora_B" in name]
    if not values:
        raise RuntimeError("no LoRA B matrices")
    return max(values)


def rows() -> list[dict]:
    found = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["id"] for row in found] != ORDER:
        raise SystemExit("preference order changed")
    return found


def pack_rows(tokenizer, found: list[dict]) -> list[dict]:
    packed = []
    for row in found:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        packed.append({
            "id": row["id"],
            "chosen_completion_tokens": chosen["tokens"] - chosen["prompt_len"],
            "rejected_completion_tokens": rejected["tokens"] - rejected["prompt_len"],
            "chosen_truncated": chosen["truncated"],
            "rejected_truncated": rejected["truncated"],
            "chosen_eot": chosen["ends_with_eot"],
            "rejected_eot": rejected["ends_with_eot"],
            "chosen": chosen,
            "rejected": rejected,
        })
    return packed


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
    if dir_hash(ORIGINAL_DPO) != EXPECTED_DPO:
        raise SystemExit("original DPO adapter changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    packed = pack_rows(tokenizer, rows())
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "direct_exposure.json").write_text(json.dumps([
        {key: row[key] for key in row if key not in {"chosen", "rejected"}} for row in packed
    ], indent=2) + "\n", encoding="utf-8")

    model = fresh()
    zero_b = b_max(model)
    probe_row = packed[0]
    with torch.no_grad():
        enabled_chosen = float(chunked_logprob(model, probe_row["chosen"]))
        with model.disable_adapter():
            disabled_chosen = float(chunked_logprob(model, probe_row["chosen"]))
    init_gap = abs(enabled_chosen - disabled_chosen)
    if zero_b != 0.0 or init_gap > 1e-4:
        raise SystemExit(f"fresh LoRA is not a no-op: B max {zero_b}, logprob gap {init_gap}")

    refs = {}
    started_ref = time.perf_counter()
    with torch.no_grad(), model.disable_adapter():
        for row in packed:
            refs[row["id"]] = {
                "chosen_logprob": float(chunked_logprob(model, row["chosen"])),
                "rejected_logprob": float(chunked_logprob(model, row["rejected"])),
            }
    reference_seconds = round(time.perf_counter() - started_ref, 2)
    policy_gap = abs(enabled_chosen - refs[probe_row["id"]]["chosen_logprob"])
    if policy_gap > 1e-4:
        raise SystemExit(f"policy and reference differ at initialization by {policy_gap}")
    (EXP / "metrics" / "direct_init.json").write_text(json.dumps({
        "init_seed": INIT_SEED,
        "lora_B_abs_max": zero_b,
        "enabled_versus_disabled_logprob_abs": init_gap,
        "policy_versus_reference_abs": policy_gap,
        "reference_seconds": reference_seconds,
        "checkpoint250_loaded": False,
    }, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics" / "direct_references.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")

    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    start = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    log_path = EXP / "metrics" / "direct_steps.jsonl"
    panel_path = EXP / "metrics" / "direct_panel.jsonl"
    checkpoints = []

    def panel(step: int) -> None:
        model.eval()
        with torch.no_grad():
            for row in packed:
                chosen = float(chunked_logprob(model, row["chosen"]))
                rejected = float(chunked_logprob(model, row["rejected"]))
                ref = refs[row["id"]]
                item = {
                    "arm": "direct_llama", "step": step, "id": row["id"],
                    "chosen_logprob": chosen, "rejected_logprob": rejected,
                    "chosen_delta": chosen - ref["chosen_logprob"],
                    "rejected_delta": rejected - ref["rejected_logprob"],
                    "chosen_per_token": chosen / row["chosen_completion_tokens"],
                    "rejected_per_token": rejected / row["rejected_completion_tokens"],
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
            raise SystemExit(f"direct step {step} reached shared or near-full device memory")
        record = {
            "arm": "direct_llama", "step": step, "pair_id": row["id"],
            "loss": float(-torch.nn.functional.logsigmoid(torch.tensor(beta_margin))),
            "policy_chosen_logprob": policy_chosen,
            "policy_rejected_logprob": policy_rejected,
            "chosen_delta": chosen_delta,
            "rejected_delta": rejected_delta,
            "raw_margin": raw_margin,
            "beta_margin": beta_margin,
            "chosen_per_token": policy_chosen / row["chosen_completion_tokens"],
            "rejected_per_token": policy_rejected / row["rejected_completion_tokens"],
            "grad_norm": float(grad_norm),
            "grad_finite": finite,
            "learning_rate": LR,
            "adapter_l1_from_init": sum(
                float((parameter.detach().float().cpu() - start[name]).abs().sum())
                for name, parameter in model.named_parameters() if name in start
            ),
            "step_seconds": round(time.perf_counter() - tick, 3),
            **usage,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print("step", step, round(record["loss"], 4), round(raw_margin, 3), usage["nvidia_used_mib"], flush=True)
        if step in SAVE_STEPS:
            panel(step)
            point = save_point(model, optimizer, EXP / "raw" / "direct_llama" / f"step_{step:02d}", step)
            checkpoints.append(point)
            model.train()
            print("saved", point["adapter_sha256"][:12], flush=True)
    identity = {
        "arm": "direct_llama",
        "init_seed": INIT_SEED,
        "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == EXPECTED_CHECKPOINT,
        "original_dpo_unchanged": dir_hash(ORIGINAL_DPO) == EXPECTED_DPO,
        "reference_seconds": reference_seconds,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "checkpoints": checkpoints,
        "optimizer_state_initialized": True,
    }
    (EXP / "metrics" / "direct_identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print("direct_training_complete", flush=True)


if __name__ == "__main__":
    main()
