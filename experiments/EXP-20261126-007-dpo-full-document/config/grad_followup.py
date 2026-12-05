"""Gradient follow-up. Thresholds are loaded from ACCEPTANCE_CRITERIA.json and are not edited here."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import (  # noqa: E402
    BETA,
    CHECKPOINT,
    PAIRS,
    PINNED,
    chunked_logprob,
    eager_logprob,
    enable_checkpoint,
    grads,
    load,
    pack,
    use_cudnn_attention,
)
from transformers import AutoTokenizer

CRITERIA_PATH = EXP / "config" / "ACCEPTANCE_CRITERIA.json"
SHORT = ROOT / "experiments/EXP-20261126-002-dpo-reproducibility"
CONTENT = ROOT / "experiments/EXP-20261126-004-dpo-content-matched"
DATA = ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity"
ORIGINAL = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter"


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


def flat(found: dict[str, torch.Tensor]) -> torch.Tensor:
    names = sorted(found)
    return torch.cat([found[name].reshape(-1).double() for name in names])


def compare(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> dict:
    names = sorted(set(left) | set(right))
    left_flat = flat(left)
    right_flat = flat({name: right[name] for name in names})
    difference = left_flat - right_flat
    left_norm = torch.linalg.vector_norm(left_flat)
    cosine = float(torch.dot(left_flat, right_flat) / (left_norm * torch.linalg.vector_norm(right_flat)))
    large = left_flat.abs() >= 1
    per_layer = []
    for layer in range(32):
        chosen = [name for name in names if f"layers.{layer}." in name]
        if not chosen:
            continue
        layer_left = flat({name: left[name] for name in chosen})
        layer_right = flat({name: right[name] for name in chosen})
        gap = layer_left - layer_right
        norm = torch.linalg.vector_norm(layer_left)
        per_layer.append({
            "layer": layer,
            "max_abs": float(gap.abs().max()),
            "relative_l2": float(torch.linalg.vector_norm(gap) / norm) if float(norm) else None,
        })
    return {
        "cosine_float64": cosine,
        "relative_l2": float(torch.linalg.vector_norm(difference) / left_norm),
        "max_abs": float(difference.abs().max()),
        "relative_max_when_abs_at_least_1": float((difference[large].abs() / left_flat[large].abs()).max()) if bool(large.any()) else None,
        "left_norm": float(left_norm),
        "right_norm": float(torch.linalg.vector_norm(right_flat)),
        "absolute_1e3_pass": float(difference.abs().max()) <= 1e-3,
        "per_layer": per_layer,
    }


def eager_joint(model, chosen, rejected, chosen_ref, rejected_ref) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    policy_chosen = eager_logprob(model, chosen)
    policy_rejected = eager_logprob(model, rejected)
    margin = BETA * ((policy_chosen - chosen_ref) - (policy_rejected - rejected_ref))
    (-F.logsigmoid(margin)).backward()
    return grads(model)


def chunked_sequential(model, chosen, rejected, chosen_ref, rejected_ref) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        policy_chosen = float(chunked_logprob(model, chosen))
        policy_rejected = float(chunked_logprob(model, rejected))
    margin = BETA * ((policy_chosen - chosen_ref) - (policy_rejected - rejected_ref))
    weight_chosen = -torch.sigmoid(torch.tensor(-margin, device=model.device)) * BETA
    weight_rejected = torch.sigmoid(torch.tensor(-margin, device=model.device)) * BETA
    (weight_chosen * chunked_logprob(model, chosen)).backward()
    (weight_rejected * chunked_logprob(model, rejected)).backward()
    return grads(model)


def snapshot(model) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}


def restore(model, saved: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved:
                parameter.copy_(saved[name])
    model.zero_grad(set_to_none=True)


def one_step_delta(model, saved: dict[str, torch.Tensor], grad_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    restore(model, saved)
    for name, parameter in model.named_parameters():
        if name in grad_dict:
            parameter.grad = grad_dict[name].to(device=parameter.device, dtype=parameter.dtype)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=5e-6)
    torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
    optimizer.step()
    delta = {
        name: (parameter.detach().float().cpu() - saved[name].float().cpu())
        for name, parameter in model.named_parameters() if name in saved
    }
    restore(model, saved)
    return delta


def fp32_hidden_check(model, batch) -> dict:
    from probe import backbone_and_head
    enable_checkpoint(model)
    decoder, head = backbone_and_head(model)
    with torch.no_grad():
        hidden = decoder(input_ids=batch["input_ids"].to(model.device), use_cache=False).last_hidden_state
    labels = batch["input_ids"].to(hidden.device).clone()
    labels[:, : batch["prompt_len"]] = -100
    weight = head.weight.detach().float()
    full = hidden.detach().float().requires_grad_(True)
    shifted = full[:, :-1, :]
    targets = labels[:, 1:]
    full_loss = F.cross_entropy(F.linear(shifted, weight).reshape(-1, weight.shape[0]), targets.reshape(-1), reduction="sum")
    full_loss.backward()
    full_grad = full.grad.detach().clone()
    chunked = hidden.detach().float().requires_grad_(True)
    chunk_loss = torch.zeros((), device=hidden.device)
    flat_hidden = chunked[:, :-1, :].reshape(-1, chunked.shape[-1])
    flat_targets = targets.reshape(-1)
    for hidden_piece, target_piece in zip(flat_hidden.split(1024), flat_targets.split(1024)):
        piece = F.cross_entropy(F.linear(hidden_piece, weight), target_piece, reduction="sum")
        chunk_loss = chunk_loss + piece
    chunk_loss.backward()
    gap = (chunked.grad.detach() - full_grad).reshape(-1).double()
    base = full_grad.reshape(-1).double()
    return {
        "loss_abs": abs(float(full_loss.detach()) - float(chunk_loss.detach())),
        "relative_l2": float(torch.linalg.vector_norm(gap) / torch.linalg.vector_norm(base)),
        "max_abs": float(gap.abs().max()),
    }


def hashes() -> dict:
    checks = {
        "checkpoint_250": sha256_file(CHECKPOINT / "adapter_model.safetensors") == "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
        "original_dpo": dir_hash(ORIGINAL) == "bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025",
    }
    for label, path, recorded in (
        ("replay_step24", SHORT / "raw/seed_299/step_24/adapter", "d1e1811a909b19fe9686b4ce75ea77fad4532ecece44c3aba6a9fea8906e54dd"),
        ("content_step24", CONTENT / "raw/step_24/adapter", "44d190d726d81a77c089c9b690008dde99a7d0b1c747fd04c4c1a467f7e3a9be"),
    ):
        checks[label] = dir_hash(path) == recorded
    for seed in (299, 301):
        identity = json.loads((SHORT / "metrics" / f"seed_{seed}_identity.json").read_text(encoding="utf-8"))
        for point in identity["checkpoints"]:
            path = SHORT / "raw" / f"seed_{seed}" / f"step_{point['step']:02d}" / "adapter"
            checks[f"replay_{seed}_step{point['step']:02d}"] = dir_hash(path) == point["adapter_sha256"]
    for arm in ("dataset_a", "dataset_b"):
        identity = json.loads((DATA / "metrics" / f"{arm}_identity.json").read_text(encoding="utf-8"))
        for point in identity["checkpoints"]:
            path = DATA / "raw" / arm / f"step_{point['step']:02d}" / "adapter"
            checks[f"{arm}_step{point['step']:02d}"] = dir_hash(path) == point["adapter_sha256"]
    content = json.loads((CONTENT / "metrics" / "identity.json").read_text(encoding="utf-8"))
    for point in content["checkpoints"]:
        path = CONTENT / "raw" / f"step_{point['step']:02d}" / "adapter"
        checks[f"content_step{point['step']:02d}"] = dir_hash(path) == point["adapter_sha256"]
    return checks


def gate(row: dict, rules: dict, prefix: str) -> list[str]:
    failed = []
    if row["cosine_float64"] < rules["float64_cosine_min"]:
        failed.append(prefix + " cosine")
    if row["relative_l2"] > rules["relative_l2_max"]:
        failed.append(prefix + " relative L2")
    if row["relative_max_when_abs_at_least_1"] is None or row["relative_max_when_abs_at_least_1"] > rules["relative_error_max_when_abs_eager_at_least_1"]:
        failed.append(prefix + " relative element")
    return failed


def main() -> None:
    rules = json.loads(CRITERIA_PATH.read_text(encoding="utf-8"))["training_may_proceed_only_if"]
    use_cudnn_attention()
    report = {"criteria_file": str(CRITERIA_PATH), "hashes": hashes(), "checks": []}
    if not all(report["hashes"].values()):
        report["status"] = "hash_mismatch"
        (EXP / "metrics").mkdir(parents=True, exist_ok=True)
        (EXP / "metrics" / "grad_followup.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise SystemExit("an existing adapter hash changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    short, long_row = rows[0], rows[1]
    model = load(tokenizer)
    saved = snapshot(model)
    cases = {
        "short_complete": short,
        "truncated_896": long_row,
    }
    limits = {"short_complete": 896, "truncated_896": 896}
    failures = []
    for name, row in cases.items():
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        chosen = pack(tokenizer, prompt, row["chosen"], limits[name])
        rejected = pack(tokenizer, prompt, row["rejected"], limits[name])
        with torch.no_grad():
            chosen_ref = float(eager_logprob(model, chosen))
            rejected_ref = float(eager_logprob(model, rejected))
            chunk_chosen = float(chunked_logprob(model, chosen))
            chunk_rejected = float(chunked_logprob(model, rejected))
        eager = eager_joint(model, chosen, rejected, chosen_ref, rejected_ref)
        chunked = chunked_sequential(model, chosen, rejected, chosen_ref, rejected_ref)
        stats = compare(eager, chunked)
        eager_delta = one_step_delta(model, saved, eager)
        chunk_delta = one_step_delta(model, saved, chunked)
        update_gap = max(float((eager_delta[key] - chunk_delta[key]).abs().max()) for key in eager_delta)
        stats.update({
            "case": name,
            "margin": "zero",
            "chosen_logprob_abs": abs(chosen_ref - chunk_chosen),
            "rejected_logprob_abs": abs(rejected_ref - chunk_rejected),
            "one_step_weight_abs": update_gap,
            "eot_supervised": chosen["ends_with_eot"],
            "truncated": chosen["truncated"],
        })
        report["checks"].append(stats)
        failures.extend(gate(stats, rules, name))
        if update_gap > rules["one_step_adamw_weight_abs_max"]:
            failures.append(name + " optimizer step")
        if max(stats["chosen_logprob_abs"], stats["rejected_logprob_abs"]) > rules["logprob_abs_max"]:
            failures.append(name + " logprob")
        print("zero", name, round(stats["cosine_float64"], 6), round(stats["relative_l2"], 6), round(stats["max_abs"], 5), round(update_gap, 8), flush=True)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": short["prompt"]}], tokenize=False, add_generation_prompt=True)
    chosen = pack(tokenizer, prompt, short["chosen"], 896)
    rejected = pack(tokenizer, prompt, short["rejected"], 896)
    with torch.no_grad():
        chosen_ref = float(eager_logprob(model, chosen))
        rejected_ref = float(eager_logprob(model, rejected))
    eager = eager_joint(model, chosen, rejected, chosen_ref, rejected_ref)
    for name, parameter in model.named_parameters():
        if name in eager:
            parameter.grad = eager[name].to(device=parameter.device, dtype=parameter.dtype)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=5e-6)
    torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
    optimizer.step()
    model.zero_grad(set_to_none=True)
    eager = eager_joint(model, chosen, rejected, chosen_ref, rejected_ref)
    chunked = chunked_sequential(model, chosen, rejected, chosen_ref, rejected_ref)
    moved = compare(eager, chunked)
    moved.update({"case": "short_complete", "margin": "nonzero_after_one_eager_step"})
    report["checks"].append(moved)
    failures.extend(gate(moved, rules, "nonzero"))
    print("nonzero", round(moved["cosine_float64"], 6), round(moved["relative_l2"], 6), round(moved["max_abs"], 5), flush=True)
    restore(model, saved)
    hidden_check = fp32_hidden_check(model, chosen)
    report["fp32_chunk_versus_full"] = hidden_check
    if hidden_check["relative_l2"] > rules["fp32_hidden_gradient_relative_l2_max"]:
        failures.append("fp32 hidden gradient")
    long_prompt = tokenizer.apply_chat_template([{"role": "user", "content": rows[1]["prompt"]}], tokenize=False, add_generation_prompt=True)
    long_chosen = pack(tokenizer, long_prompt, rows[1]["chosen"], 2048)
    long_rejected = pack(tokenizer, long_prompt, rows[1]["rejected"], 2048)
    with torch.no_grad():
        long_chosen_ref = float(eager_logprob(model, long_chosen))
        long_rejected_ref = float(eager_logprob(model, long_rejected))
    boundary = compare(
        eager_joint(model, long_chosen, long_rejected, long_chosen_ref, long_rejected_ref),
        chunked_sequential(model, long_chosen, long_rejected, long_chosen_ref, long_rejected_ref),
    )
    boundary.update({"case": "chunk_boundary_2048", "chosen_tokens": long_chosen["tokens"]})
    report["chunk_boundary_2048"] = {key: value for key, value in boundary.items() if key != "per_layer"}
    if boundary["relative_l2"] > rules["chunk_boundary_2048_relative_l2_max"]:
        failures.append("2048 chunk boundary")
    report["failures"] = failures
    report["training_allowed"] = not failures
    report["absolute_1e3_remains_failed"] = any(not row["absolute_1e3_pass"] for row in report["checks"])
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "grad_followup.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("training_allowed", report["training_allowed"], failures, flush=True)
    if failures:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
