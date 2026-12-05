"""Teacher-forced termination probabilities. Does not update or save weights."""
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
ORIGINAL = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
CONTENT = ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/pairs.jsonl"
ADAPTERS = {
    "checkpoint_250": ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250",
    "original_dpo": ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter",
    "replay_step24": ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/raw/seed_299/step_24/adapter",
    "content_step24": ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/step_24/adapter",
    "dataset_a_step24": ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/dataset_a/step_24/adapter",
    "dataset_b_step24": ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/dataset_b/step_24/adapter",
}
SENT = (".", "?", "!")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load(tokenizer, adapter: Path):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return model


def contexts(tokenizer) -> list[dict]:
    original = read_jsonl(ORIGINAL)
    content = {row["id"]: row["rejected"] for row in read_jsonl(CONTENT)}
    built = []
    for row in original:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        for side, text in (("chosen", row["chosen"]), ("base_rejected", row["rejected"]), ("paraphrase_rejected", content[row["id"]])):
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
            sentence_at = []
            for index, (start, end) in enumerate(offsets):
                snippet = text[max(0, end - 1):end]
                sentence_at.append(bool(snippet) and snippet[-1] in SENT)
            boundary = None
            midpoint = None
            for index in range(20, max(21, len(ids) - 5)):
                if sentence_at[index] and index < len(ids) - 1 and not sentence_at[index + 1]:
                    boundary = index
                    break
            for index in range(len(ids) // 2, len(ids) - 1):
                if not sentence_at[index]:
                    midpoint = index
                    break
            built.append({
                "id": row["id"],
                "side": side,
                "prompt_len": len(prompt_ids),
                "ids": prompt_ids + ids + [tokenizer.eos_token_id],
                "answer_tokens": len(ids),
                "boundary": None if boundary is None else len(prompt_ids) + boundary,
                "midpoint": None if midpoint is None else len(prompt_ids) + midpoint,
                "sentence_final": sentence_final(text),
            })
    return built


def logp_at(logits, index: int, token: int) -> float:
    return float(F.log_softmax(logits[index].float(), dim=-1)[token])


def measure(model, tokenizer, rows: list[dict], period_ids: list[int], phrase_ids: dict[str, int]) -> list[dict]:
    eos = tokenizer.eos_token_id
    end_of_text = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
    found = []
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor([row["ids"]], device=model.device)
            logits = model(input_ids=ids).logits[0]
            positions = {
                "document_end": row["prompt_len"] + row["answer_tokens"] - 1,
                "interior_boundary": row["boundary"],
                "interior_mid": row["midpoint"],
            }
            record = {"id": row["id"], "side": row["side"], "sentence_final": row["sentence_final"], "tokens": len(row["ids"])}
            content_logps = []
            for position in range(row["prompt_len"] - 1, row["prompt_len"] + row["answer_tokens"] - 1):
                target = row["ids"][position + 1]
                if target == eos:
                    continue
                content_logps.append(logp_at(logits, position, target))
            record["mean_content_logprob"] = sum(content_logps) / len(content_logps) if content_logps else None
            for name, position in positions.items():
                if position is None:
                    record[name] = None
                    continue
                target = row["ids"][position + 1]
                record[name] = {
                    "true_id": target,
                    "true_is_eos": target == eos,
                    "logp_eos": logp_at(logits, position, eos),
                    "logp_end_of_text": logp_at(logits, position, end_of_text),
                    "logp_period": max(logp_at(logits, position, token) for token in period_ids),
                    "logp_true": logp_at(logits, position, target),
                    "phrase_logp": {label: logp_at(logits, position, token) for label, token in phrase_ids.items()},
                }
            found.append(record)
            del logits
    return found


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    period_ids = []
    for text in (".", " ."):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            period_ids.append(ids[0])
    phrase_ids = {}
    for phrase in ("In conclusion", "To summarize", "Overall"):
        ids = tokenizer(" " + phrase, add_special_tokens=False)["input_ids"]
        phrase_ids[phrase] = ids[0]
    rows = contexts(tokenizer)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    out = EXP / "metrics" / "termination_probs.jsonl"
    if out.exists():
        out.unlink()
    for name, adapter in ADAPTERS.items():
        model = load(tokenizer, adapter)
        measured = measure(model, tokenizer, rows, period_ids, phrase_ids)
        with out.open("a", encoding="utf-8") as handle:
            for row in measured:
                row["adapter"] = name
                handle.write(json.dumps(row) + "\n")
        del model
        torch.cuda.empty_cache()
        print("measured", name, len(measured), flush=True)
    print("period_ids", period_ids, "phrases", phrase_ids, flush=True)


if __name__ == "__main__":
    main()
