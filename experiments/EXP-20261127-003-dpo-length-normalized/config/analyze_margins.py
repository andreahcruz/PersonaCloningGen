"""Compare sequence-summed and length-normalized margins on the same 12 pairs."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
CONTROL = ROOT / "experiments/EXP-20261126-007-dpo-full-document/metrics/full_5137_panel.jsonl"
REFS = ROOT / "experiments/EXP-20261126-007-dpo-full-document/metrics/references.json"
EXPOSURE = ROOT / "experiments/EXP-20261126-007-dpo-full-document/metrics/token_exposure.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = sum((x - mx) ** 2 for x in xs) ** 0.5
    den_y = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (den_x * den_y) if den_x and den_y else None


def main() -> None:
    validation = json.loads((EXP / "metrics" / "objective_validation.json").read_text(encoding="utf-8"))
    l0 = validation["l0"]
    lengths = {row["id"]: row for row in validation["lengths"]}
    refs = json.loads(REFS.read_text(encoding="utf-8"))["full_5137"]
    control_panel = read_jsonl(CONTROL)
    ours = read_jsonl(EXP / "metrics" / "panel.jsonl")
    steps = read_jsonl(EXP / "metrics" / "steps.jsonl")
    control_steps = read_jsonl(ROOT / "experiments/EXP-20261126-007-dpo-full-document/metrics/full_5137_steps.jsonl")

    def enrich(row, source):
        n_c = lengths[row["id"]]["n_chosen"]
        n_r = lengths[row["id"]]["n_rejected"]
        ref = refs[row["id"]]
        delta_c = row["chosen_logprob"] - ref["chosen_logprob"]
        delta_r = row["rejected_logprob"] - ref["rejected_logprob"]
        return {
            "source": source, "step": row["step"], "id": row["id"],
            "chosen_delta": delta_c, "rejected_delta": delta_r,
            "chosen_per_token_delta": delta_c / n_c, "rejected_per_token_delta": delta_r / n_r,
            "standard_margin": 0.1 * (delta_c - delta_r),
            "normalized_margin": 0.1 * l0 * (delta_c / n_c - delta_r / n_r),
            "n_chosen": n_c, "n_rejected": n_r,
            "rejected_share_of_standard": abs(delta_r) / (abs(delta_c) + abs(delta_r)) if abs(delta_c) + abs(delta_r) else None,
        }

    summary = {"l0": l0, "panels": {}}
    for step in (0, 12, 24):
        block = {}
        for source, rows in (("full_document", control_panel), ("length_normalized", ours)):
            items = [enrich(row, source) for row in rows if row["step"] == step]
            block[source] = {
                "mean_chosen_delta": mean(items, "chosen_delta"),
                "mean_rejected_delta": mean(items, "rejected_delta"),
                "mean_chosen_per_token_delta": mean(items, "chosen_per_token_delta"),
                "mean_rejected_per_token_delta": mean(items, "rejected_per_token_delta"),
                "mean_standard_margin": mean(items, "standard_margin"),
                "mean_normalized_margin": mean(items, "normalized_margin"),
                "positive_standard": sum(row["standard_margin"] > 0 for row in items),
                "positive_normalized": sum(row["normalized_margin"] > 0 for row in items),
                "standard_margin_vs_chosen_length_corr": corr([row["n_chosen"] for row in items], [row["standard_margin"] for row in items]),
                "normalized_margin_vs_chosen_length_corr": corr([row["n_chosen"] for row in items], [row["normalized_margin"] for row in items]),
                "blog236": next(row for row in items if row["id"] == "blog:236"),
                "pairs": items,
            }
        summary["panels"][str(step)] = block
    summary["training"] = {
        "length_normalized_mean_loss": mean(steps, "loss"),
        "length_normalized_mean_grad_norm": mean(steps, "grad_norm"),
        "length_normalized_final_l1": steps[-1]["adapter_l1_from_init"],
        "full_document_mean_loss": mean(control_steps, "loss"),
        "full_document_mean_grad_norm": mean(control_steps, "grad_norm"),
        "full_document_final_l1": control_steps[-1]["adapter_l1_from_init"],
        "losses_are_not_comparable": True,
    }
    (EXP / "metrics" / "margin_comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "step24_full_standard": summary["panels"]["24"]["full_document"]["mean_standard_margin"],
        "step24_length_standard": summary["panels"]["24"]["length_normalized"]["mean_standard_margin"],
        "step24_length_normalized_margin": summary["panels"]["24"]["length_normalized"]["mean_normalized_margin"],
        "l1": [summary["training"]["full_document_final_l1"], summary["training"]["length_normalized_final_l1"]],
    }, indent=2))


if __name__ == "__main__":
    main()
