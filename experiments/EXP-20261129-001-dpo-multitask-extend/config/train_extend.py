"""Resume multitask DPO at step 8000 and train one authorized pass."""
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
OLD = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask"
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, CHECKPOINT, PINNED, chunked_logprob, load, pack, use_cudnn_attention  # noqa: E402
from transformers import AutoTokenizer

EXPECTED_BASE = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_PASS2 = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
EXPECTED_PAIRS = "57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e"
LR = 5e-7
LIMIT = 5137
START = 8000
END = 12000
SAVE_STEPS = {9000, 10000, 11000, 12000}
PANEL_STEPS = {12000}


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


def pairs_hash(rows: list[dict]) -> str:
    import hashlib
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)
    return hashlib.sha256(payload.encode()).hexdigest()


def resources() -> dict:
    torch.cuda.synchronize()
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used, "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
    }


def main() -> None:
    use_cudnn_attention()
    lock = json.loads((ROOT / "research_campaign/DPO_EXTENSIVE_TRAINING_RECIPE_LOCK.json").read_text(encoding="utf-8"))
    if lock.get("learning_rate") != LR or sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_BASE:
        raise SystemExit("recipe or checkpoint 250 changed")
    if dir_hash(OLD / "raw/multitask/step_8000/adapter") != EXPECTED_PASS2:
        raise SystemExit("pass-2 adapter hash changed")
    orders = json.loads((EXP / "metrics/pair_order.json").read_text(encoding="utf-8"))
    visits = orders["pass_3"]
    if len(visits) != 4000 or len(set(visits)) != 4000:
        raise SystemExit("pass 3 order is not 4000 unique ids")
    found = [json.loads(line) for line in (OLD / "raw/pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if pairs_hash(found) != EXPECTED_PAIRS:
        raise SystemExit("frozen dataset hash changed")
    by_id = {row["id"]: row for row in found}
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    packed = {}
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
    log_path = EXP / "metrics/steps.jsonl"
    panel_path = EXP / "metrics/panel.jsonl"
    completed = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()] if log_path.exists() else []
    last_save = max((step for step in SAVE_STEPS if (EXP / f"raw/extend/step_{step:05d}/adapter").exists()), default=START)
    if completed and completed[-1]["step"] != last_save:
        completed = [row for row in completed if row["step"] <= last_save]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in completed), encoding="utf-8")
    if last_save >= END:
        print("training_complete", flush=True)
        return
    refs = json.loads((OLD / "metrics/references.json").read_text(encoding="utf-8"))
    model = load(tokenizer)
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    source = OLD / "raw/multitask/step_8000" if last_save == START else EXP / f"raw/extend/step_{last_save:05d}"
    set_peft_model_state_dict(model, load_file(source / "adapter/adapter_model.safetensors"))
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    state = torch.load(source / "optimizer.pt", map_location="cpu", weights_only=False)
    if int(state.get("step", last_save)) != last_save and last_save != START:
        raise SystemExit("optimizer step does not match the checkpoint")
    optimizer.load_state_dict(state["optimizer"])
    rates = sorted({group["lr"] for group in optimizer.param_groups})
    if rates != [LR]:
        raise SystemExit(f"restored learning rate is {rates}")
    validation = {
        "resumed_from_step": last_save,
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "pass2_adapter_sha256": EXPECTED_PASS2,
        "pairs_sha256": EXPECTED_PAIRS,
        "learning_rate": rates[0],
        "scheduler": None,
        "rng_state_saved_in_source": False,
        "dropout": 0,
        "beta": BETA,
        "reference_cache_seconds": refs.get("__seconds__"),
        "reference_init_gap": refs.get("__init_gap_first8__"),
        "optimizer_loaded": True,
    }
    (EXP / "metrics/resume_validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print("resume_ok", last_save, rates[0], flush=True)
    start = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    identity_path = EXP / "metrics/identity.json"
    checkpoints = json.loads(identity_path.read_text(encoding="utf-8")).get("checkpoints", []) if identity_path.exists() and last_save > START else []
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
                if index % 400 == 0:
                    print("panel", step, index, flush=True)
        model.train()

    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for step_index in range(last_save, END):
        step = step_index + 1
        pair_id = visits[step_index - START]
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
            "step": step, "pair_id": pair_id, "task_key": row["task_key"], "pass": 3,
            "pre_update_loss": float(-torch.nn.functional.logsigmoid(torch.tensor(margin))),
            "pre_update_margin": margin, "grad_norm": grad_norm, "update_norm": update_norm, "grad_finite": finite,
            "chosen_delta": policy_chosen - ref["chosen_logprob"], "rejected_delta": policy_rejected - ref["rejected_logprob"],
            "chosen_per_token": policy_chosen / row["chosen_completion_tokens"],
            "rejected_per_token": policy_rejected / row["rejected_completion_tokens"],
            "supervised_tokens": row["chosen_completion_tokens"] + row["rejected_completion_tokens"],
            "adapter_l1_from_resume": sum(float((parameter.detach().float().cpu() - start[name]).abs().sum()) for name, parameter in model.named_parameters() if name in start),
            "step_seconds": round(time.perf_counter() - tick, 3), **usage,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0 or step in SAVE_STEPS:
            print("step", step, round(record["pre_update_loss"], 4), round(margin, 3), round(update_norm, 5), usage["nvidia_used_mib"], flush=True)
        if step in PANEL_STEPS:
            panel(step)
        if step in SAVE_STEPS:
            directory = EXP / "raw/extend" / f"step_{step:05d}"
            adapter = directory / "adapter"
            model.save_pretrained(adapter)
            optimizer_path = directory / "optimizer.pt"
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, optimizer_path)
            point = {"step": step, "adapter_sha256": dir_hash(adapter), "optimizer_sha256": sha256_file(optimizer_path)}
            checkpoints.append(point)
            identity_path.write_text(json.dumps({
                "learning_rate": LR, "steps_expected_this_run": END, "steps_completed": step,
                "checkpoint250_unchanged": sha256_file(CHECKPOINT / "adapter_model.safetensors") == EXPECTED_BASE,
                "pass2_unchanged": dir_hash(OLD / "raw/multitask/step_8000/adapter") == EXPECTED_PASS2,
                "elapsed_seconds": round(time.perf_counter() - started, 1), "checkpoints": checkpoints,
            }, indent=2) + "\n", encoding="utf-8")
            model.train()
            print("saved", step, point["adapter_sha256"][:12], flush=True)
    print("training_complete", flush=True)


if __name__ == "__main__":
    main()
