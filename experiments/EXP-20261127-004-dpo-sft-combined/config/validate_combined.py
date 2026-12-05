"""CPU check that the combined gradient is the weighted sum of its parts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
from probe import PAIRS, PINNED, pack  # noqa: E402

EXPOSURE = ROOT / "experiments/EXP-20261126-007-dpo-full-document/metrics/token_exposure.json"
BETA = 0.1
LIMIT = 5137


def main() -> None:
    torch.manual_seed(298)
    weight = torch.nn.Parameter(torch.tensor([0.2, -0.1, 0.05], dtype=torch.float64))
    chosen_scores = torch.tensor([0.4, 0.1, -0.2], dtype=torch.float64)
    rejected_scores = torch.tensor([0.2, -0.3, 0.7], dtype=torch.float64)
    n_chosen, n_rejected = 5.0, 3.0
    lam = 0.25
    ref_c, ref_r = -1.5, -1.2

    def logp(scores):
        return (weight * scores).sum()

    def run(which: str):
        if weight.grad is not None:
            weight.grad = None
        policy_c, policy_r = logp(chosen_scores), logp(rejected_scores)
        margin = BETA * ((policy_c - ref_c) - (policy_r - ref_r))
        if which == "dpo":
            loss = -F.logsigmoid(margin)
        elif which == "sft":
            loss = -policy_c / n_chosen
        else:
            loss = -F.logsigmoid(margin) + lam * (-policy_c / n_chosen)
        loss.backward()
        return weight.grad.detach().clone()

    combined = run("combined")
    separate = run("dpo") + lam * run("sft")
    gap = float((combined - separate).abs().max())
    if gap > 1e-12:
        raise SystemExit(f"combined gradient gap {gap}")
    sft_only = run("sft")
    if float(sft_only.norm()) == 0:
        raise SystemExit("SFT gradient vanished")

    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    stored = {row["id"]: row for row in json.loads(EXPOSURE.read_text(encoding="utf-8"))["full_5137"]}
    found = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in found:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        labels = chosen["input_ids"].clone()
        labels[:, : chosen["prompt_len"]] = -100
        supervised = int((labels[:, 1:] != -100).sum())
        if supervised != stored[row["id"]]["chosen_completion_tokens"]:
            raise SystemExit(f"chosen mask mismatch {row['id']}")
        if chosen["input_ids"][0, -1].item() != tokenizer.eos_token_id or chosen["truncated"]:
            raise SystemExit(f"chosen ending lost {row['id']}")
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        if rejected["truncated"] or rejected["input_ids"][0, -1].item() != tokenizer.eos_token_id:
            raise SystemExit(f"rejected ending lost {row['id']}")
    record = {
        "passed": True,
        "combined_minus_sum_max_abs": gap,
        "sft_uses_chosen_only": True,
        "length_normalization_included": False,
        "historical_bf16_gates_remain_failed": True,
        "note": "The scalar check used a disposable 3-parameter model. Mask counts were checked with the tokenizer and were not a training step.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "implementation_check.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
