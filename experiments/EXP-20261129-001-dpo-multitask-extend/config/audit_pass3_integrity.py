"""Read-only audit of pass-3 resume, order, dynamics, and evaluation. Does not train."""
from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
BLOG = ROOT / "experiments/EXP-20261127-007-dpo-full-blog"
OLD = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask"
EXP = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def step_audit(path: Path) -> dict:
    steps = []
    seconds = 0.0
    by_pass = Counter()
    ids = defaultdict(list)
    for row in read_jsonl(path):
        steps.append(int(row["step"]))
        seconds += float(row["step_seconds"])
        by_pass[int(row.get("pass", 0))] += 1
        ids[int(row.get("pass", 0))].append(row["pair_id"])
    gaps = [right - left for left, right in zip(steps, steps[1:]) if right - left != 1]
    per_pass = {}
    for label, values in ids.items():
        per_pass[str(label)] = {"n": len(values), "unique": len(set(values)), "duplicated_ids": len(values) - len(set(values))}
    return {
        "n": len(steps), "first": steps[0], "last": steps[-1], "gap_count": len(gaps),
        "sum_step_seconds": round(seconds, 1), "passes": dict(by_pass), "id_coverage": per_pass,
    }


def task_dynamics(path: Path, pass_value: int) -> dict:
    buckets = defaultdict(list)
    for row in read_jsonl(path):
        if int(row.get("pass", 0)) != pass_value:
            continue
        buckets[row["task_key"]].append(row)
    report = {}
    for task, rows in sorted(buckets.items()):
        def avg(key):
            return sum(float(row[key]) for row in rows) / len(rows)
        report[task] = {
            "n": len(rows),
            "loss": avg("pre_update_loss"),
            "margin": avg("pre_update_margin"),
            "grad": avg("grad_norm"),
            "update": avg("update_norm"),
            "chosen": avg("chosen_delta"),
            "rejected": avg("rejected_delta"),
            "chosen_per_token": avg("chosen_per_token"),
            "rejected_per_token": avg("rejected_per_token"),
            "loss_below_0_001": sum(float(row["pre_update_loss"]) < 0.001 for row in rows),
            "supervised_tokens": sum(int(row["supervised_tokens"]) for row in rows),
        }
    return report


def edge_updates(path: Path, low: int, high: int) -> dict:
    values = [float(row["update_norm"]) for row in read_jsonl(path) if low <= int(row["step"]) <= high]
    grads = [float(row["grad_norm"]) for row in read_jsonl(path) if low <= int(row["step"]) <= high]
    return {"n": len(values), "mean_update": sum(values) / len(values), "mean_grad": sum(grads) / len(grads)}


def panel_means(path: Path) -> dict:
    buckets = defaultdict(lambda: defaultdict(list))
    for row in read_jsonl(path):
        buckets[int(row["step"])][row["task_key"]].append(row)
    report = {}
    for step, tasks in buckets.items():
        report[str(step)] = {}
        for task, rows in sorted(tasks.items()):
            report[str(step)][task] = {
                "n": len(rows),
                "chosen": sum(float(row["chosen_delta"]) for row in rows) / len(rows),
                "rejected": sum(float(row["rejected_delta"]) for row in rows) / len(rows),
                "chosen_per_token": sum(float(row["chosen_per_token"]) for row in rows) / len(rows),
                "rejected_per_token": sum(float(row["rejected_per_token"]) for row in rows) / len(rows),
            }
    return report


def order_audit() -> dict:
    old = json.loads((OLD / "metrics/pair_order.json").read_text(encoding="utf-8"))
    new = json.loads((EXP / "metrics/pair_order.json").read_text(encoding="utf-8"))
    tasks = {}
    for row in read_jsonl(OLD / "raw/pairs.jsonl"):
        tasks[row["id"]] = row["task_key"]
    report = {}
    ids = set(old["pass_1"])
    for name, order in {"pass_1": old["pass_1"], "pass_2": old["pass_2"], "pass_3": new["pass_3"]}.items():
        counts = Counter(tasks[item] for item in order)
        quartiles = []
        size = len(order) // 4
        for index in range(4):
            chunk = order[index * size:(index + 1) * size]
            quartiles.append(dict(Counter(tasks[item] for item in chunk)))
        report[name] = {
            "n": len(order), "unique": len(set(order)), "matches_pass1_set": set(order) == ids,
            "counts": dict(counts), "quartiles": quartiles,
        }
    same_position = sum(left == right for left, right in zip(old["pass_2"], new["pass_3"]))
    prefix = 0
    for left, right in zip(old["pass_2"], new["pass_3"]):
        if left != right:
            break
        prefix += 1
    report["pass3_versus_pass2"] = {
        "same_position_count": same_position,
        "shared_prefix": prefix,
        "pass3_seed": 2984002,
    }
    return report


def optimizer_summary(path: Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    opt = blob["optimizer"]
    steps = []
    exp_sq = 0.0
    sq_sq = 0.0
    numel = 0
    for state in opt["state"].values():
        step = state["step"]
        steps.append(float(step.detach().reshape(-1)[0]) if torch.is_tensor(step) else float(step))
        exp = state["exp_avg"].detach().float()
        second = state["exp_avg_sq"].detach().float()
        exp_sq += float(exp.pow(2).sum())
        sq_sq += float(second.pow(2).sum())
        numel += exp.numel()
    groups = []
    for group in opt["param_groups"]:
        groups.append({
            "lr": group.get("lr"), "weight_decay": group.get("weight_decay"),
            "betas": group.get("betas"), "eps": group.get("eps"),
            "amsgrad": group.get("amsgrad"), "n_params": len(group.get("params", [])),
        })
    return {
        "wrapper_step": blob.get("step"), "n_state": len(opt["state"]), "numel": numel,
        "adam_step_min": min(steps), "adam_step_max": max(steps), "adam_step_unique": sorted(set(steps))[:5],
        "exp_avg_l2": exp_sq ** 0.5, "exp_avg_sq_l2": sq_sq ** 0.5, "groups": groups,
    }


def moment_cosine(left: Path, right: Path) -> dict:
    a = torch.load(left, map_location="cpu", weights_only=False)["optimizer"]["state"]
    b = torch.load(right, map_location="cpu", weights_only=False)["optimizer"]["state"]
    keys = sorted(a)
    cosines = []
    second = []
    shape_mismatch = 0
    for key in keys:
        left_tensor = a[key]["exp_avg"].detach().float().reshape(-1)
        right_tensor = b[key]["exp_avg"].detach().float().reshape(-1)
        if left_tensor.shape != right_tensor.shape:
            shape_mismatch += 1
            continue
        denom = float(left_tensor.norm() * right_tensor.norm())
        cosines.append(float(torch.dot(left_tensor, right_tensor) / denom) if denom else 1.0)
        left_sq = a[key]["exp_avg_sq"].detach().float().reshape(-1)
        right_sq = b[key]["exp_avg_sq"].detach().float().reshape(-1)
        denom_sq = float(left_sq.norm() * right_sq.norm())
        second.append(float(torch.dot(left_sq, right_sq) / denom_sq) if denom_sq else 1.0)
    cosines.sort()
    second.sort()
    return {
        "n": len(cosines), "shape_mismatch": shape_mismatch,
        "exp_avg_cosine_min": cosines[0], "exp_avg_cosine_median": cosines[len(cosines) // 2],
        "exp_avg_cosine_below_0_99": sum(value < 0.99 for value in cosines),
        "exp_avg_sq_cosine_min": second[0], "exp_avg_sq_cosine_median": second[len(second) // 2],
    }


def adapter_l1(left: Path, right: Path) -> dict:
    from safetensors.torch import load_file
    a = load_file(left)
    b = load_file(right)
    if set(a) != set(b):
        return {"key_match": False}
    total = 0.0
    for key in a:
        total += float((a[key].float() - b[key].float()).abs().sum())
    return {"key_match": True, "n_tensors": len(a), "l1": total}


def answer_hash(path: Path, arm: str) -> str:
    rows = []
    for row in read_jsonl(path):
        if row.get("arm") == arm and str(row.get("prompt_id", "")).startswith("development:"):
            rows.append((row["prompt_id"], row.get("seed"), row.get("answer")))
    rows.sort()
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def contrast(path: Path, key: str) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    item = report["paired"][key]
    return {
        metric: {"mean": item[metric]["mean_diff"], "low": item[metric]["ci_low"], "high": item[metric]["ci_high"], "n": item[metric]["n"]}
        for metric in ("full_style", "perspective")
    }


def main() -> None:
    report = {
        "blog_steps": step_audit(BLOG / "metrics/steps.jsonl"),
        "multitask_steps": step_audit(OLD / "metrics/steps.jsonl"),
        "pass3_steps": step_audit(EXP / "metrics/steps.jsonl"),
        "blog_identity_elapsed": json.loads((BLOG / "metrics/identity.json").read_text(encoding="utf-8"))["elapsed_seconds"],
        "multitask_identity_elapsed": json.loads((OLD / "metrics/identity.json").read_text(encoding="utf-8"))["elapsed_seconds"],
        "pass3_identity_elapsed": json.loads((EXP / "metrics/identity.json").read_text(encoding="utf-8"))["elapsed_seconds"],
        "orders": order_audit(),
        "dynamics": {
            "pass_1": task_dynamics(OLD / "metrics/steps.jsonl", 1),
            "pass_2": task_dynamics(OLD / "metrics/steps.jsonl", 2),
            "pass_3": task_dynamics(EXP / "metrics/steps.jsonl", 3),
        },
        "edges": {
            "pass2_last_50": edge_updates(OLD / "metrics/steps.jsonl", 7951, 8000),
            "pass3_first_50": edge_updates(EXP / "metrics/steps.jsonl", 8001, 8050),
            "pass3_last_50": edge_updates(EXP / "metrics/steps.jsonl", 11951, 12000),
        },
        "panels": {
            "passes_1_2": panel_means(OLD / "metrics/panel.jsonl"),
            "pass_3": panel_means(EXP / "metrics/panel.jsonl"),
        },
        "optimizers": {
            "step_8000": optimizer_summary(OLD / "raw/multitask/step_8000/optimizer.pt"),
            "step_9000": optimizer_summary(EXP / "raw/extend/step_09000/optimizer.pt"),
            "step_12000": optimizer_summary(EXP / "raw/extend/step_12000/optimizer.pt"),
        },
        "moment_cosine_8000_to_9000": moment_cosine(
            OLD / "raw/multitask/step_8000/optimizer.pt", EXP / "raw/extend/step_09000/optimizer.pt",
        ),
        "adapter_l1_8000_to_9000": adapter_l1(
            OLD / "raw/multitask/step_8000/adapter/adapter_model.safetensors",
            EXP / "raw/extend/step_09000/adapter/adapter_model.safetensors",
        ),
        "answer_hashes": {
            "pass1_source": answer_hash(OLD / "raw/generations.jsonl", "multitask_pass1"),
            "pass1_reused": answer_hash(EXP / "raw/generations.jsonl", "multitask_pass1"),
            "pass2_source": answer_hash(OLD / "raw/generations.jsonl", "multitask_pass2"),
            "pass2_reused": answer_hash(EXP / "raw/generations.jsonl", "multitask_pass2"),
        },
        "blog_contrasts": {
            "pass1_minus_checkpoint_250": contrast(BLOG / "metrics/paired.json", "blog_pass1_minus_checkpoint_250"),
            "pass2_minus_pass1": contrast(BLOG / "metrics/paired.json", "blog_pass2_minus_blog_pass1"),
            "pass2_minus_checkpoint_250": contrast(BLOG / "metrics/paired.json", "blog_pass2_minus_checkpoint_250"),
        },
    }
    destination = EXP / "metrics/pass3_integrity_audit.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", destination)


if __name__ == "__main__":
    main()
