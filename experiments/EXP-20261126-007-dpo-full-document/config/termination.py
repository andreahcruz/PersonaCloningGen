"""End-of-turn log probabilities without materializing the full vocabulary tensor."""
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
from host_finetune.relabel_continuations import sentence_final

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
GENERATIONS = EXP / "raw" / "generations.jsonl"
ADAPTERS = {
    "checkpoint_250": ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250",
    "original_dpo": ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter",
    "optimized_896_step24": EXP / "raw/short_896/step_24/adapter",
    "full_document_step24": EXP / "raw/full_5137/step_24/adapter",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def article_rows(tokenizer) -> list[dict]:
    built = []
    for row in read_jsonl(PAIRS):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["chosen"], add_special_tokens=False)["input_ids"]
        ids = prompt_ids + answer_ids
        final = sentence_final(row["chosen"])
        boundary = None
        for index, token in enumerate(answer_ids[:-1]):
            piece = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if piece.endswith((".", "?", "!")) and index > 20:
                boundary = len(prompt_ids) + index
                break
        built.append({
            "id": row["id"],
            "ids": ids,
            "end_position": len(ids) - 1,
            "boundary": boundary,
            "sentence_final": bool(final),
        })
    return built


def main() -> None:
    articles = None
    records = []
    drafts = [row for row in read_jsonl(GENERATIONS) if row["arm"] == "checkpoint_250" and row.get("answer") and not sentence_final(row["answer"])]
    drafts = drafts[:8]
    for name, adapter in ADAPTERS.items():
        tokenizer, model = load(adapter)
        eos = tokenizer.eos_token_id
        if articles is None:
            articles = article_rows(tokenizer)
        for row in articles:
            ids = torch.tensor([row["ids"]], device=model.device)
            record = {
                "arm": name, "id": row["id"], "sentence_final": row["sentence_final"],
                "end_eos": token_logprob(model, ids, row["end_position"], eos),
            }
            if row["boundary"] is not None:
                record["interior_eos"] = token_logprob(model, ids, row["boundary"], eos)
                record["interior_true"] = token_logprob(model, ids, row["boundary"], row["ids"][row["boundary"] + 1])
            records.append(record)
        for draft in drafts:
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": draft["instruction"]}], tokenize=False, add_generation_prompt=True)
            ids = tokenizer(prompt, add_special_tokens=False)["input_ids"] + tokenizer(draft["answer"], add_special_tokens=False)["input_ids"]
            tensor = torch.tensor([ids], device=model.device)
            records.append({
                "arm": name, "id": draft["prompt_id"], "kind": "incomplete_draft_prefix",
                "end_eos": token_logprob(model, tensor, len(ids) - 1, eos),
            })
        del model
        torch.cuda.empty_cache()
        print("measured", name, flush=True)
    (EXP / "metrics" / "termination.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    print("termination_done", len(records), flush=True)


if __name__ == "__main__":
    main()
