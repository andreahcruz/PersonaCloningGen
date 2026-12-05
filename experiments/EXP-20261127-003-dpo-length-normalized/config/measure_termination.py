"""Repeat the frozen termination-prefix diagnostic. No new preference pairs."""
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
MANIFEST = ROOT / "experiments/EXP-20261127-002-dpo-controlled-termination/metrics/diagnostic_manifest.json"
ADAPTERS = {
    "checkpoint_250": ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250",
    "full_document_step24": ROOT / "experiments/EXP-20261126-007-dpo-full-document/raw/full_5137/step_24/adapter",
    "length_norm_step24": EXP / "raw/length_normalized/step_24/adapter",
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


def token_logprob(model, input_ids, position, token) -> float:
    decoder = model.base_model.model.model
    head = model.base_model.model.lm_head
    with torch.no_grad():
        hidden = decoder(input_ids=input_ids, use_cache=False).last_hidden_state[:, position:position + 1, :]
        logits = F.linear(hidden, head.weight)
        return float(F.log_softmax(logits.float(), dim=-1)[0, 0, token])


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = []
    prepared = None
    for name, adapter in ADAPTERS.items():
        tokenizer, model = load(adapter)
        eos = tokenizer.eos_token_id
        if prepared is None:
            prepared = []
            for row in manifest["items"]:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["instruction"]}], tokenize=False, add_generation_prompt=True,
                )
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                full = tokenizer(row["natural_text"], add_special_tokens=False)["input_ids"]
                prefix = tokenizer(row["interrupted_prefix"], add_special_tokens=False)["input_ids"]
                if full[: len(prefix)] != prefix:
                    raise SystemExit(f"prefix mismatch {row['id']}")
                prepared.append({
                    "id": row["id"], "prompt_ids": prompt_ids, "full": full, "prefix": prefix,
                    "next_token": full[len(prefix)], "interior": int(row["interior_token_index"]),
                })
        for item in prepared:
            prefix_ids = torch.tensor([item["prompt_ids"] + item["prefix"]], device=model.device)
            full_ids = torch.tensor([item["prompt_ids"] + item["full"]], device=model.device)
            rows.append({
                "arm": name, "id": item["id"],
                "interrupt_eos": token_logprob(model, prefix_ids, prefix_ids.shape[1] - 1, eos),
                "interrupt_next": token_logprob(model, prefix_ids, prefix_ids.shape[1] - 1, item["next_token"]),
                "interior_eos": token_logprob(model, full_ids, len(item["prompt_ids"]) + item["interior"], eos),
                "ending_eos": token_logprob(model, full_ids, full_ids.shape[1] - 1, eos),
            })
        del model
        torch.cuda.empty_cache()
        print("measured", name, flush=True)
    (EXP / "metrics" / "termination.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    by = {(row["arm"], row["id"]): row for row in rows}
    ids = [row["id"] for row in prepared]
    report = {}
    for metric in ("interrupt_eos", "interrupt_next", "interior_eos", "ending_eos"):
        diffs = [by[("length_norm_step24", item)][metric] - by[("full_document_step24", item)][metric] for item in ids]
        report[metric] = summarize_paired(diffs, seed=298)
        report[metric]["length_mean"] = sum(by[("length_norm_step24", item)][metric] for item in ids) / len(ids)
        report[metric]["full_mean"] = sum(by[("full_document_step24", item)][metric] for item in ids) / len(ids)
        report[metric]["checkpoint_mean"] = sum(by[("checkpoint_250", item)][metric] for item in ids) / len(ids)
    (EXP / "metrics" / "termination_paired.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("termination_done", flush=True)


if __name__ == "__main__":
    main()
