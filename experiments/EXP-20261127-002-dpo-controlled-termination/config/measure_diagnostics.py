"""Teacher-forced termination probabilities on the frozen diagnostic families."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_tools.bootstrap_ci import summarize_paired

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTERS = {
    "checkpoint_250": ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250",
    "original_dpo": ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter",
    "termination_step12": EXP / "raw/termination/step_12/adapter",
    "termination_step24": EXP / "raw/termination/step_24/adapter",
}


def load(adapter: Path):
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return tokenizer, model


def token_logprob(model, input_ids: torch.Tensor, position: int, token: int) -> float:
    decoder = model.base_model.model.model
    head = model.base_model.model.lm_head
    with torch.no_grad():
        hidden = decoder(input_ids=input_ids, use_cache=False).last_hidden_state[:, position:position + 1, :]
        logits = F.linear(hidden, head.weight)
        return float(F.log_softmax(logits.float(), dim=-1)[0, 0, token])


def contexts(tokenizer) -> list[dict]:
    manifest = json.loads((EXP / "metrics" / "diagnostic_manifest.json").read_text(encoding="utf-8"))
    built = []
    for row in manifest["items"]:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["instruction"]}], tokenize=False, add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full = tokenizer(row["natural_text"], add_special_tokens=False)["input_ids"]
        prefix = tokenizer(row["interrupted_prefix"], add_special_tokens=False)["input_ids"]
        if full[: len(prefix)] != prefix:
            raise SystemExit(f"diagnostic prefix mismatch {row['id']}")
        interior = int(row["interior_token_index"])
        built.append({
            "id": row["id"],
            "group_id": row["group_id"],
            "unconventional": bool(row["unconventional_ending"]),
            "prompt_ids": prompt_ids,
            "full": full,
            "prefix": prefix,
            "next_token": full[len(prefix)],
            "interior": interior,
            "interior_next": full[interior + 1],
        })
    return built


def main() -> None:
    rows = []
    prepared = None
    for name, adapter in ADAPTERS.items():
        tokenizer, model = load(adapter)
        eos = tokenizer.eos_token_id
        if prepared is None:
            prepared = contexts(tokenizer)
        for item in prepared:
            prefix_ids = torch.tensor([item["prompt_ids"] + item["prefix"]], device=model.device)
            full_ids = torch.tensor([item["prompt_ids"] + item["full"]], device=model.device)
            prefix_pos = prefix_ids.shape[1] - 1
            interior_pos = len(item["prompt_ids"]) + item["interior"]
            rows.append({
                "arm": name, "id": item["id"], "group_id": item["group_id"],
                "unconventional": item["unconventional"],
                "interrupt_eos": token_logprob(model, prefix_ids, prefix_pos, eos),
                "interrupt_next": token_logprob(model, prefix_ids, prefix_pos, item["next_token"]),
                "interior_eos": token_logprob(model, full_ids, interior_pos, eos),
                "ending_eos": token_logprob(model, full_ids, full_ids.shape[1] - 1, eos),
            })
        del model
        torch.cuda.empty_cache()
        print("measured", name, flush=True)
    (EXP / "metrics" / "diagnostics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    by = {(row["arm"], row["id"]): row for row in rows}
    ids = [row["id"] for row in prepared]
    metrics = ("interrupt_eos", "interrupt_next", "interior_eos", "ending_eos")
    report = {}
    for left in ("termination_step12", "termination_step24"):
        for right in ("original_dpo", "checkpoint_250"):
            block = {}
            for metric in metrics:
                diffs = [by[(left, item)][metric] - by[(right, item)][metric] for item in ids]
                block[metric] = summarize_paired(diffs, seed=298)
            ending_minus_interior = [
                (by[(left, item)]["ending_eos"] - by[(right, item)]["ending_eos"])
                - (by[(left, item)]["interior_eos"] - by[(right, item)]["interior_eos"])
                for item in ids
            ]
            block["ending_change_minus_interior_change"] = summarize_paired(ending_minus_interior, seed=298)
            report[f"{left}_minus_{right}"] = block
    unconventional = [row["id"] for row in prepared if row["unconventional"]]
    if unconventional:
        diffs = [
            by[("termination_step24", item)]["ending_eos"] - by[("original_dpo", item)]["ending_eos"]
            for item in unconventional
        ]
        report["unconventional_ending_eos_step24_minus_original"] = {
            "n": len(diffs), **summarize_paired(diffs, seed=298),
        }
    (EXP / "metrics" / "diagnostic_paired.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("diagnostics_done", len(rows), "unconventional", len(unconventional), flush=True)


if __name__ == "__main__":
    main()
