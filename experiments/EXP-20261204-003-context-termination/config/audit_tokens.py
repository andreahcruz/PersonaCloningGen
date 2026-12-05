"""Audit the overnight training sequences without loading the model.

Reads the EXP-20261204-002 training files and applies the same collate the
trainer used. It does not rewrite those files.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261204-002-arch-search"
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))
from bench_train import collate  # noqa: E402

EOT = 128009
CAP = 2048


def mean(values: list[float]) -> float | None:
    return None if not values else statistics.fmean(values)


def pct(part: int, whole: int) -> float | None:
    return None if not whole else round(100 * part / whole, 2)


def quant(values: list[int]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    def at(q: float) -> int:
        index = min(len(ordered) - 1, int(q * (len(ordered) - 1)))
        return ordered[index]
    return {"n": len(values), "mean": round(mean(values), 1), "p50": at(0.5), "p75": at(0.75), "p90": at(0.9), "max": ordered[-1]}


def main() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct", local_files_only=True)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    token_info = {
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "eot_string": tokenizer.convert_ids_to_tokens(EOT),
        "eot_id_checked": EOT,
        "pad_equals_eot": pad_id == EOT,
    }
    matrix = json.loads((PREV / "config/matrix.json").read_text(encoding="utf-8"))
    rows_out = []
    examples = []
    longest = None
    for config in matrix:
        path = PREV / "raw/train" / f"{config['id']}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        seq_lens = []
        prompt_lens = []
        target_lens = []
        eot = 0
        eot_supervised = 0
        clipped = 0
        clipped_lost_eot = 0
        supervised_complete = 0
        supervised_incomplete = 0
        supervised_tokens = 0
        for row in rows:
            ids = row["input_ids"]
            prompt_len = row["prompt_len"]
            target = ids[prompt_len:]
            seq_lens.append(len(ids))
            prompt_lens.append(prompt_len)
            target_lens.append(len(target))
            has_eot = bool(ids) and ids[-1] == EOT
            eot += int(has_eot)
            batch = collate([row], pad_id, CAP)
            labels = batch["labels"][0].tolist()
            # Trainer loss shifts labels by one. The last label is the token predicted from the preceding position.
            shift_labels = labels[1:]
            supervised = [token for token in shift_labels if token != -100]
            supervised_tokens += len(supervised)
            eot_in_loss = EOT in supervised
            eot_supervised += int(eot_in_loss)
            was_clipped = len(ids) > CAP
            clipped += int(was_clipped)
            if was_clipped and not eot_in_loss:
                clipped_lost_eot += 1
            if eot_in_loss and not was_clipped:
                supervised_complete += len(supervised)
            else:
                supervised_incomplete += len(supervised)
            if longest is None or len(ids) > longest["length"]:
                longest = {"id": config["id"], "row_id": row["id"], "length": len(ids), "prompt_len": prompt_len, "ids": ids}
        rows_out.append({
            "id": config["id"],
            "specialization": config["specialization"],
            "retrieval": config["retrieval"],
            "profile": config["profile"],
            "style": config["style"],
            "format": config["format"],
            "sequences": len(rows),
            "seq": quant(seq_lens),
            "prompt": quant(prompt_lens),
            "target": quant(target_lens),
            "pct_eot_present": pct(eot, len(rows)),
            "pct_eot_in_shifted_loss": pct(eot_supervised, len(rows)),
            "pct_clipped_by_2048": pct(clipped, len(rows)),
            "clipped_lost_eot": clipped_lost_eot,
            "supervised_tokens": supervised_tokens,
            "supervised_tokens_complete": supervised_complete,
            "supervised_tokens_incomplete": supervised_incomplete,
        })
        print(config["id"], len(rows), "max", max(seq_lens), "eot", eot, flush=True)

    def bucket(pred) -> dict:
        chosen = [row for row in rows_out if pred(row)]
        return {
            "configs": len(chosen),
            "sequences": sum(row["sequences"] for row in chosen),
            "pct_eot_present": pct(sum(round(row["pct_eot_present"] * row["sequences"] / 100) for row in chosen), sum(row["sequences"] for row in chosen)),
            "pct_eot_in_shifted_loss": pct(sum(round(row["pct_eot_in_shifted_loss"] * row["sequences"] / 100) for row in chosen), sum(row["sequences"] for row in chosen)),
            "pct_clipped": pct(sum(round(row["pct_clipped_by_2048"] * row["sequences"] / 100) for row in chosen), sum(row["sequences"] for row in chosen)),
            "prompt_max": max(row["prompt"]["max"] for row in chosen),
            "target_mean": round(mean([row["target"]["mean"] for row in chosen]), 1),
            "seq_max": max(row["seq"]["max"] for row in chosen),
        }

    summary = {
        "tokenizer": token_info,
        "sequence_cap": CAP,
        "label_shift": "Hugging Face causal LM uses logits[:-1] against labels[1:]. The end-of-turn id is supervised when it is the last label and the label before it is not the only unmasked position.",
        "round2_uses_same_files": True,
        "by_specialization": {spec: bucket(lambda row, spec=spec: row["specialization"] == spec) for spec in ("blog", "linkedin", "x", "joint")},
        "by_retrieval_blog": {ret: bucket(lambda row, ret=ret: row["specialization"] == "blog" and row["retrieval"] == ret) for ret in ("none", "dense", "lightrag")},
        "heaviest": max(rows_out, key=lambda row: row["seq"]["max"]),
        "any_clipped": sum(row["clipped_lost_eot"] + round(row["pct_clipped_by_2048"] * row["sequences"] / 100) for row in rows_out),
        "configs": rows_out,
    }
    # Representative decodes. Labels are the supervised target, including the end-of-turn token.
    picks = []
    for name, wanted in (
        ("short_x", "x__none__p0s0f0"),
        ("long_blog_context_free", "blog__none__p0s0f0"),
        ("context_heavy_blog", "blog__dense__p1s1f1"),
        ("context_heavy_x", "x__lightrag__p1s1f1"),
    ):
        rows = json.loads((PREV / "raw/train" / f"{wanted}.json").read_text(encoding="utf-8"))
        row = max(rows, key=lambda item: len(item["input_ids"]))
        if name == "short_x":
            row = min(rows, key=lambda item: len(item["input_ids"]))
        ids = row["input_ids"]
        prompt_len = row["prompt_len"]
        target_ids = ids[prompt_len:]
        batch = collate([row], pad_id, CAP)
        labels = batch["labels"][0].tolist()
        supervised_ids = [token for token in labels[1:] if token != -100]
        picks.append({
            "case": name,
            "config_id": wanted,
            "row_id": row["id"],
            "sequence_tokens": len(ids),
            "prompt_tokens": prompt_len,
            "target_tokens": len(target_ids),
            "last_input_id": ids[-1],
            "last_supervised_id": supervised_ids[-1] if supervised_ids else None,
            "eot_is_last_supervised": bool(supervised_ids) and supervised_ids[-1] == EOT,
            "clipped": len(ids) > CAP,
            "target_tail": tokenizer.decode(target_ids[-24:], skip_special_tokens=False),
            "supervised_tail": tokenizer.decode(supervised_ids[-24:], skip_special_tokens=False),
            "prompt_head": tokenizer.decode(ids[: min(40, prompt_len)], skip_special_tokens=False),
        })
    if longest is not None:
        ids = longest["ids"]
        picks.append({
            "case": "longest_training_sequence",
            "config_id": longest["id"],
            "row_id": longest["row_id"],
            "sequence_tokens": longest["length"],
            "prompt_tokens": longest["prompt_len"],
            "last_input_id": ids[-1],
            "tail": tokenizer.decode(ids[-24:], skip_special_tokens=False),
        })
    out_dir = EXP / "metrics"
    raw_dir = EXP / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "token_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (raw_dir / "token_examples.json").write_text(json.dumps(picks, indent=2), encoding="utf-8")
    print(json.dumps({
        "pad_equals_eot": token_info["pad_equals_eot"],
        "eot_token": token_info["eot_string"],
        "blog_none_seq_max": next(row["seq"]["max"] for row in rows_out if row["id"] == "blog__none__p0s0f0"),
        "blog_dense_full_seq_max": next(row["seq"]["max"] for row in rows_out if row["id"] == "blog__dense__p1s1f1"),
        "any_clipped_sequences": summary["any_clipped"],
        "min_eot_pct": min(row["pct_eot_present"] for row in rows_out),
        "min_eot_loss_pct": min(row["pct_eot_in_shifted_loss"] for row in rows_out),
    }, indent=2))


if __name__ == "__main__":
    main()
