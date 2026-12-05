"""Set lambda so the summed initial SFT gradient is 25 percent of the DPO gradient."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import BETA, CHECKPOINT, PAIRS, PINNED, chunked_logprob, load, pack, use_cudnn_attention  # noqa: E402
from transformers import AutoTokenizer

EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
ORDER = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]
LIMIT = 5137


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture(model) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().float().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }


def zeros_like(sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: torch.zeros_like(value) for name, value in sample.items()}


def add(total, grad, scale: float) -> None:
    for name, value in grad.items():
        total[name] += value * scale


def dot(left, right) -> float:
    return float(sum(torch.sum(left[name] * right[name]) for name in left))


def norm(grad) -> float:
    return dot(grad, grad) ** 0.5


def main() -> None:
    if not (EXP / "metrics" / "implementation_check.json").exists():
        raise SystemExit("implementation check is missing")
    use_cudnn_attention()
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    found = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["id"] for row in found] != ORDER:
        raise SystemExit("pair order changed")
    model = load(tokenizer)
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
    summed_dpo = None
    summed_sft = None
    per_pair = []
    for row in packed:
        model.zero_grad(set_to_none=True)
        chunked_logprob(model, row["chosen"]).backward()
        chosen_grad = capture(model)
        model.zero_grad(set_to_none=True)
        chunked_logprob(model, row["rejected"]).backward()
        rejected_grad = capture(model)
        model.zero_grad(set_to_none=True)
        dpo = zeros_like(chosen_grad)
        sft = zeros_like(chosen_grad)
        add(dpo, chosen_grad, -0.5 * BETA)
        add(dpo, rejected_grad, 0.5 * BETA)
        add(sft, chosen_grad, -1.0 / row["n_chosen"])
        if summed_dpo is None:
            summed_dpo, summed_sft = dpo, sft
        else:
            add(summed_dpo, dpo, 1.0)
            add(summed_sft, sft, 1.0)
        per_pair.append({
            "id": row["id"], "n_chosen": row["n_chosen"], "n_rejected": row["n_rejected"],
            "dpo_grad_norm": norm(dpo), "sft_grad_norm": norm(sft),
        })
        print("calibrated", row["id"], round(per_pair[-1]["dpo_grad_norm"], 4), round(per_pair[-1]["sft_grad_norm"], 6), flush=True)
    dpo_norm = norm(summed_dpo)
    sft_norm = norm(summed_sft)
    if not (dpo_norm == dpo_norm and sft_norm == sft_norm) or sft_norm < 1e-8 or dpo_norm < 1e-8:
        raise SystemExit(f"degenerate gradient norms dpo={dpo_norm} sft={sft_norm}")
    lam = 0.25 * dpo_norm / sft_norm
    cosine = dot(summed_dpo, summed_sft) / (dpo_norm * sft_norm)
    record = {
        "aggregation": "sum of the 12 unclipped pair gradients at a zero DPO margin",
        "target_weighted_sft_fraction": 0.25,
        "unweighted_dpo_grad_norm": dpo_norm,
        "unweighted_sft_grad_norm": sft_norm,
        "lambda_sft": lam,
        "weighted_sft_grad_norm": lam * sft_norm,
        "weighted_fraction_of_dpo": (lam * sft_norm) / dpo_norm,
        "gradient_cosine": cosine,
        "per_pair": per_pair,
        "limitation": "The summed norm lets a long pair dominate. Norms are bf16 chunked backward gradients, not the failed eager-float32 reference.",
    }
    (EXP / "metrics" / "calibration.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("lambda_sft", "unweighted_dpo_grad_norm", "unweighted_sft_grad_norm", "gradient_cosine")}, indent=2))


if __name__ == "__main__":
    main()
