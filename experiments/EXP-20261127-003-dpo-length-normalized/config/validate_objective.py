"""Check the length-normalized objective before any training step."""
from __future__ import annotations

import json
import statistics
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
PRIOR_GENERATIONS = ROOT / "experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
ORDER = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]
BETA = 0.1
LIMIT = 5137
ATOL = 1e-6


def median_even(values: list[int]) -> float:
    ordered = sorted(values)
    if len(ordered) != 24:
        raise SystemExit(f"expected 24 lengths, found {len(ordered)}")
    return (ordered[11] + ordered[12]) / 2


def coefficients(margin: torch.Tensor, n_chosen: float, n_rejected: float, l0: float) -> tuple[torch.Tensor, torch.Tensor]:
    scale = torch.sigmoid(-margin) * BETA * l0
    return -scale / n_chosen, scale / n_rejected


def case(name: str, n_chosen: float, n_rejected: float, l0: float, delta_c: float, delta_r: float) -> dict:
    logp_c = torch.tensor(delta_c, dtype=torch.float64, requires_grad=True)
    logp_r = torch.tensor(delta_r, dtype=torch.float64, requires_grad=True)
    margin = BETA * l0 * (logp_c / n_chosen - logp_r / n_rejected)
    loss = -F.logsigmoid(margin)
    loss.backward()
    analytical_c, analytical_r = coefficients(margin.detach(), n_chosen, n_rejected, l0)
    gap_c = abs(float(logp_c.grad) - float(analytical_c))
    gap_r = abs(float(logp_r.grad) - float(analytical_r))
    standard_margin = BETA * (delta_c - delta_r)
    standard_c = -torch.sigmoid(torch.tensor(-standard_margin, dtype=torch.float64)) * BETA
    standard_r = torch.sigmoid(torch.tensor(-standard_margin, dtype=torch.float64)) * BETA
    return {
        "name": name,
        "margin": float(margin.detach()),
        "loss": float(loss.detach()),
        "autograd_gap_chosen": gap_c,
        "autograd_gap_rejected": gap_r,
        "matches_standard_margin": abs(float(margin.detach()) - standard_margin) < ATOL,
        "matches_standard_gradient": max(abs(float(analytical_c) - float(standard_c)), abs(float(analytical_r) - float(standard_r))) < ATOL,
        "passed": gap_c < ATOL and gap_r < ATOL,
    }


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    found = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["id"] for row in found] != ORDER:
        raise SystemExit("pair order changed")
    stored = {row["id"]: row for row in json.loads(EXPOSURE.read_text(encoding="utf-8"))["full_5137"]}
    lengths = []
    rows = []
    for row in found:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen = pack(tokenizer, prompt, row["chosen"], LIMIT)
        rejected = pack(tokenizer, prompt, row["rejected"], LIMIT)
        for side, packed in (("chosen", chosen), ("rejected", rejected)):
            labels = packed["input_ids"].clone()
            labels[:, : packed["prompt_len"]] = -100
            supervised = int((labels[:, 1:] != -100).sum())
            if supervised != packed["tokens"] - packed["prompt_len"]:
                raise SystemExit(f"mask count mismatch {row['id']} {side}")
            if packed["input_ids"][0, -1].item() != tokenizer.eos_token_id:
                raise SystemExit(f"missing end-of-turn {row['id']} {side}")
            if packed["truncated"]:
                raise SystemExit(f"truncated {row['id']} {side}")
            if supervised != stored[row["id"]][f"{side}_completion_tokens"]:
                raise SystemExit(f"length drift {row['id']} {side}")
        n_chosen = chosen["tokens"] - chosen["prompt_len"]
        n_rejected = rejected["tokens"] - rejected["prompt_len"]
        lengths.extend([n_chosen, n_rejected])
        rows.append({"id": row["id"], "n_chosen": n_chosen, "n_rejected": n_rejected})
    l0 = median_even(lengths)
    if abs(l0 - statistics.median(lengths)) > ATOL:
        raise SystemExit("median definition drifted")
    checks = [
        case("equal_length_matches_standard", l0, l0, l0, 4.0, -2.0),
        case("equal_length_not_l0_scales", 400, 400, l0, 3.0, 1.0),
        case("unequal_blog236_lengths", 5062, 713, l0, 20.0, -30.0),
        case("zero_margin", 800, 500, l0, 0.0, 0.0),
    ]
    equal = checks[0]
    unequal = checks[2]
    zero = checks[3]
    if not equal["matches_standard_margin"] or not equal["matches_standard_gradient"]:
        raise SystemExit("equal-length case did not recover standard DPO")
    if unequal["matches_standard_gradient"]:
        raise SystemExit("unequal lengths unexpectedly matched the unnormalized gradient")
    if abs(zero["loss"] - float(torch.log(torch.tensor(2.0)))) > 1e-8:
        raise SystemExit("zero margin loss is not log(2)")
    if not all(item["passed"] for item in checks):
        raise SystemExit("autograd mismatch")
    topics = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == "development" and row.get("condition") == "p0":
            topics.append({"prompt_id": row["prompt_id"], "stratum": row["stratum"]})
    words = {}
    for line in PRIOR_GENERATIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") == "checkpoint_250" and str(row.get("prompt_id", "")).startswith("development:"):
            words[row["prompt_id"]] = len((row.get("answer") or "").split())
    if len(words) != 24 or len(topics) != 24:
        raise SystemExit("development split is incomplete")
    cutoff = statistics.median(list(words.values()))
    record = {
        "passed": True,
        "l0": l0,
        "lengths": rows,
        "pooled_lengths_sorted": sorted(lengths),
        "central_pair": sorted(lengths)[11:13],
        "beta": BETA,
        "ceiling": LIMIT,
        "checks": checks,
        "standard_dpo_gradient_gates_remain_failed": True,
        "short_long_cutoff_checkpoint250_words": cutoff,
        "strata": topics,
        "note": "Validation used disposable CPU scalars and the tokenizer. It did not train and did not reopen the failed eager-gradient gates.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "objective_validation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"l0": l0, "central": record["central_pair"], "cutoff": cutoff, "passed": True}, indent=2))


if __name__ == "__main__":
    main()
