"""Recover stored paired comparisons. Do not rescore and do not treat overlap as equivalence."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
METRICS = ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "words", "sentence_final", "citation_artifact")
SOURCES = {
    "full_document": ROOT / "experiments/EXP-20261126-007-dpo-full-document/metrics/paired.json",
    "direct_phase": ROOT / "experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/paired.json",
    "length_normalized": ROOT / "experiments/EXP-20261127-003-dpo-length-normalized/metrics/paired.json",
    "replay": ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/metrics/paired.json",
}
WANTED = [
    "full_document_step24_minus_checkpoint_250",
    "full_document_step24_minus_original_dpo",
    "full_document_step24_minus_optimized_896_step24",
    "optimized_896_step24_minus_checkpoint_250",
    "optimized_896_step24_minus_replay_step24",
    "original_dpo_minus_checkpoint_250",
    "length_norm_step24_minus_full_document_step24",
    "length_norm_step24_minus_checkpoint_250",
    "length_norm_step24_minus_original_dpo",
    "length_norm_step24_minus_unmodified_llama",
    "direct_dpo_step24_minus_unmodified_llama",
    "direct_dpo_step24_minus_checkpoint_250",
]


def pull(blob: dict, key: str) -> dict | None:
    paired = blob.get("paired", blob)
    block = paired.get(key)
    if not block:
        return None
    return {
        metric: {
            "n": block[metric].get("n"),
            "mean_diff": block[metric].get("mean_diff"),
            "ci_low": block[metric].get("ci_low"),
            "ci_high": block[metric].get("ci_high"),
        }
        for metric in METRICS if metric in block
    }


def main() -> None:
    loaded = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in SOURCES.items()}
    found = {}
    for key in WANTED:
        hits = []
        for name, blob in loaded.items():
            item = pull(blob, key)
            if item:
                hits.append({"source": name, "metrics": item})
        found[key] = hits[0] if hits else {"unavailable": True}
    means = {}
    for name, blob in loaded.items():
        if "means" in blob:
            means[name] = {
                arm: {metric: values.get(metric) for metric in ("full_style", "perspective", "words", "sentence_final_n", "cap_n")}
                for arm, values in blob["means"].items()
            }
    record = {
        "contract": "development p0, 24 titles, temperature 0.7, top_p 0.9, repetition penalty 1.15, 2008 new tokens",
        "october_relabeled_sft_on_this_contract": "unavailable",
        "note": "An unresolved interval is not equivalence. October Relabeled SFT was not scored as its own arm on this generation contract.",
        "comparisons": found,
        "means": means,
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "recovered_comparisons.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    missing = [key for key, value in found.items() if value.get("unavailable")]
    print(json.dumps({"recovered": len(found) - len(missing), "missing": missing}, indent=2))


if __name__ == "__main__":
    main()
