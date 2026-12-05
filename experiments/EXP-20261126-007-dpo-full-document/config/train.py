"""Matched 896 and 5137 DPO arms. Existing adapters are read-only."""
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
from probe import (  # noqa: E402
    BETA,
    CHECKPOINT,
    PAIRS,
    PINNED,
    chunked_logprob,
    load,
    pack,
    use_cudnn_attention,
)
from transformers import AutoTokenizer

CACHE = ROOT / "experiments/EXP-20261124-001-authentic-dpo/metrics/reference_logprobs.json"
REPLAY_PANEL = ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/metrics/seed_299_panel.jsonl"
EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
STEPS = 24
LR = 5e-6
SAVE_STEPS = {6, 12, 18, 24}
ORDER = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]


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


def rows() -> list[dict]:
    found = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["id"] for row in found] != ORDER:
        raise SystemExit("preference order changed")
    return found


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


def exposure(tokenizer, found: list[dict], limit: int) -> list[dict]:
    packed = []
    for row in found:
        prompt = chat(tokenizer, row["prompt"])
        chosen = pack(tokenizer, prompt, row["chosen"], limit)
        rejected = pack(tokenizer, prompt, row["rejected"], limit)
        packed.append({
            "id": row["id"],
            "chosen_tokens": chosen["tokens"],
            "rejected_tokens": rejected["tokens"],
            "chosen_completion_tokens": chosen["tokens"] - chosen["prompt_len"],
            "rejected_completion_tokens": rejected["tokens"] - rejected["prompt_len"],
            "chosen_truncated": chosen["truncated"],
            "rejected_truncated": rejected["truncated"],
            "chosen_eot": chosen["ends_with_eot"],
            "rejected_eot": rejected["ends_with_eot"],
            "length_ratio": round(chosen["tokens"] / rejected["tokens"], 4),
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })
    return packed


def verify_sequences(tokenizer, found: list[dict], packed: dict[str, list[dict]]) -> None:
    short = {row["id"]: row for row in packed["short_896"]}
    full = {row["id"]: row for row in packed["full_5137"]}
    if any(row["chosen_truncated"] or not row["chosen_eot"] for row in full.values()):
        raise SystemExit("a full-document chosen article was cut or lost its end-of-turn token")
    replay = [
        json.loads(line) for line in REPLAY_PANEL.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    step0 = {row["id"]: row for row in replay if row.get("step") == 0 and row.get("seed") == 299}
    for row in found:
        again = pack(tokenizer, short[row["id"]]["prompt"], row["chosen"], 896)
        if again["input_ids"].tolist() != short[row["id"]]["chosen"]["input_ids"].tolist():
            raise SystemExit(f"short chosen tokens are not stable for {row['id']}")
        if step0 and again["tokens"] - again["prompt_len"] != step0[row["id"]]["chosen_completion_tokens"]:
            raise SystemExit(f"short chosen length does not match the replay for {row['id']}")
    archived = {row["id"]: row for row in json.loads(CACHE.read_text(encoding="utf-8"))}
    return archived


def save_point(model, optimizer, directory: Path, step: int) -> dict:
    adapter = directory / "adapter"
    model.save_pretrained(adapter)
    optimizer_path = directory / "optimizer.pt"
    torch.save({"step": step, "optimizer": optimizer.state_dict()}, optimizer_path)
    return {"step": step, "adapter_sha256": dir_hash(adapter), "optimizer_sha256": sha256_file(optimizer_path)}


def train_arm(tokenizer, arm: str, packed_rows: list[dict], refs: dict[str, dict]) -> None:
    model = load(tokenizer)
    before = sha256_file(CHECKPOINT / "adapter_model.safetensors")
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    start = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    log_path = EXP / "metrics" / f"{arm}_steps.jsonl"
    panel_path = EXP / "metrics" / f"{arm}_panel.jsonl"
    checkpoints = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    reference_seconds = refs["__seconds__"]

    def panel(step: int) -> None:
        model.eval()
        with torch.no_grad():
            for row in packed_rows:
                chosen = float(chunked_logprob(model, row["chosen"]))
                rejected = float(chunked_logprob(model, row["rejected"]))
                item = {
                    "arm": arm, "step": step, "id": row["id"],
                    "chosen_logprob": chosen, "rejected_logprob": rejected,
                    "chosen_per_token": chosen / row["chosen_completion_tokens"],
                    "rejected_per_token": rejected / row["rejected_completion_tokens"],
                }
                with panel_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(item) + "\n")
        model.train()

    panel(0)
    for step_index in range(STEPS):
        step = step_index + 1
        row = packed_rows[step_index % len(packed_rows)]
        tick = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            policy_chosen = float(chunked_logprob(model, row["chosen"]))
            policy_rejected = float(chunked_logprob(model, row["rejected"]))
        ref = refs[row["id"]]
        margin = BETA * ((policy_chosen - ref["chosen_logprob"]) - (policy_rejected - ref["rejected_logprob"]))
        weight_chosen = -torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
        weight_rejected = torch.sigmoid(torch.tensor(-margin, device="cuda")) * BETA
        (weight_chosen * chunked_logprob(model, row["chosen"])).backward()
        (weight_rejected * chunked_logprob(model, row["rejected"])).backward()
        finite = all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.requires_grad)
        grad_norm = torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        usage = resources()
        if usage["shared_mib"] > 0 or usage["nvidia_used_mib"] >= 16000:
            raise SystemExit(f"{arm} step {step} reached shared or near-full device memory")
        record = {
            "arm": arm, "step": step, "pair_id": row["id"],
            "loss": float(-torch.nn.functional.logsigmoid(torch.tensor(margin))),
            "policy_chosen_logprob": policy_chosen,
            "policy_rejected_logprob": policy_rejected,
            "chosen_per_token": policy_chosen / row["chosen_completion_tokens"],
            "rejected_per_token": policy_rejected / row["rejected_completion_tokens"],
            "ref_chosen_logprob": ref["chosen_logprob"],
            "ref_rejected_logprob": ref["rejected_logprob"],
            "implicit_reward_chosen": BETA * (policy_chosen - ref["chosen_logprob"]),
            "implicit_reward_rejected": BETA * (policy_rejected - ref["rejected_logprob"]),
            "preference_margin": margin,
            "preference_accuracy": int(margin > 0),
            "grad_norm": float(grad_norm),
            "grad_finite": finite,
            "learning_rate": LR,
            "adapter_l1_from_init": sum(float((parameter.detach().float().cpu() - start[name]).abs().sum()) for name, parameter in model.named_parameters() if name in start),
            "chosen_completion_tokens": row["chosen_completion_tokens"],
            "rejected_completion_tokens": row["rejected_completion_tokens"],
            "step_seconds": round(time.perf_counter() - tick, 3),
            **usage,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print("step", arm, step, round(record["loss"], 4), round(margin, 3), usage["nvidia_used_mib"], flush=True)
        if step in SAVE_STEPS:
            panel(step)
            point = save_point(model, optimizer, EXP / "raw" / arm / f"step_{step:02d}", step)
            checkpoints.append(point)
            model.train()
            print("saved", arm, point["adapter_sha256"][:12], flush=True)
    identity = {
        "arm": arm,
        "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == before,
        "reference_seconds": reference_seconds,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "checkpoints": checkpoints,
        "optimizer_state_initialized": True,
    }
    (EXP / "metrics" / f"{arm}_identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    del model, optimizer
    torch.cuda.empty_cache()


def references(tokenizer, packed_rows: list[dict], archived: dict) -> dict:
    model = load(tokenizer)
    model.eval()
    started = time.perf_counter()
    found = {}
    with torch.no_grad():
        for row in packed_rows:
            found[row["id"]] = {
                "chosen_logprob": float(chunked_logprob(model, row["chosen"])),
                "rejected_logprob": float(chunked_logprob(model, row["rejected"])),
            }
    seconds = round(time.perf_counter() - started, 2)
    del model
    torch.cuda.empty_cache()
    found["__seconds__"] = seconds
    if archived is not None:
        gaps = {}
        for row in packed_rows:
            old = archived[row["id"]]
            gaps[row["id"]] = {
                "chosen_abs": abs(found[row["id"]]["chosen_logprob"] - old["ref_chosen"]),
                "rejected_abs": abs(found[row["id"]]["rejected_logprob"] - old["ref_rejected"]),
            }
        (EXP / "metrics").mkdir(parents=True, exist_ok=True)
        (EXP / "metrics" / "reference_gap_versus_eager_cache.json").write_text(json.dumps(gaps, indent=2) + "\n", encoding="utf-8")
    return found


def main() -> None:
    use_cudnn_attention()
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    found = rows()
    packed = {
        "short_896": exposure(tokenizer, found, 896),
        "full_5137": exposure(tokenizer, found, 5137),
    }
    archived = verify_sequences(tokenizer, found, packed)
    public = {
        arm: [{key: row[key] for key in row if key not in {"prompt", "chosen", "rejected"}} for row in packed[arm]]
        for arm in packed
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "token_exposure.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
    short_refs = references(tokenizer, packed["short_896"], archived)
    full_refs = references(tokenizer, packed["full_5137"], None)
    (EXP / "metrics" / "references.json").write_text(json.dumps({
        "short_896": {key: value for key, value in short_refs.items() if key != "__seconds__"},
        "full_5137": {key: value for key, value in full_refs.items() if key != "__seconds__"},
        "short_seconds": short_refs["__seconds__"],
        "full_seconds": full_refs["__seconds__"],
    }, indent=2) + "\n", encoding="utf-8")
    train_arm(tokenizer, "short_896", packed["short_896"], short_refs)
    train_arm(tokenizer, "full_5137", packed["full_5137"], full_refs)
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed during training")
    print("training_complete", flush=True)


if __name__ == "__main__":
    main()
