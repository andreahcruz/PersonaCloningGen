"""Token-level audit of the four frozen preference files. Does not train or print articles."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.relabel_continuations import is_structural, sentence_final
from transformers import AutoTokenizer

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
MAX_LENGTH = 896
DATASETS = {
    "original": ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    "dataset_a": ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_a.jsonl",
    "dataset_b": ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_b.jsonl",
    "content_matched": ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/pairs.jsonl",
}
URL_RE = re.compile(r"(https?://|t\.co/|pic\.twitter\.com)\S*\s*$", re.I)
ELLIPSIS_RE = re.compile(r"(?:\.\.\.|…)\s*$")
WORD_RE = re.compile(r"[A-Za-z0-9']+")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chat(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
    )


def ending_class(text: str, source: str | None) -> dict:
    stripped = (text or "").rstrip()
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    previous = lines[-2] if len(lines) > 1 else ""
    source_stripped = (source or "").rstrip()
    flags = {
        "sentence_final": bool(sentence_final(stripped)),
        "structural": bool(is_structural(stripped)),
        "url": bool(URL_RE.search(last)),
        "ellipsis": bool(ELLIPSIS_RE.search(last)),
        "ends_alnum": bool(last) and last[-1].isalnum(),
        "last_line_words": len(WORD_RE.findall(last)),
        "previous_line_sentence_final": bool(sentence_final(previous)) if previous else False,
        "source_available": source is not None,
        "matches_source_rstrip": source is not None and stripped == source_stripped,
        "source_continues": source is not None and source_stripped.startswith(stripped) and len(source_stripped) > len(stripped),
        "source_sentence_final": bool(sentence_final(source_stripped)) if source else None,
    }
    if flags["sentence_final"]:
        label = "sentence_final"
        uncertainty = "low"
    elif flags["url"]:
        label = "link_or_formatting"
        uncertainty = "low"
    elif flags["structural"]:
        label = "heading_list_or_colon"
        uncertainty = "low"
    elif flags["ellipsis"]:
        label = "intentional_stylistic_fragment"
        uncertainty = "medium"
    elif flags["source_continues"] and flags["ends_alnum"]:
        label = "preprocessing_or_extraction_cut"
        uncertainty = "medium"
    elif flags["previous_line_sentence_final"] and flags["last_line_words"] <= 8:
        label = "intentional_stylistic_fragment"
        uncertainty = "medium"
    elif flags["ends_alnum"] and not flags["sentence_final"]:
        label = "unfinished_or_fragment"
        uncertainty = "high"
    else:
        label = "other_legitimate_or_unclear"
        uncertainty = "high"
    flags["class"] = label
    flags["uncertainty"] = uncertainty
    flags["last_line_sha256"] = hashlib.sha256(last.encode("utf-8")).hexdigest()
    return flags


def retoken_report(tokenizer, text: str) -> dict:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    again = tokenizer(decoded, add_special_tokens=False)["input_ids"]
    exact_text = decoded == text
    exact_ids = again == ids
    first = None
    if not exact_ids:
        limit = min(len(ids), len(again))
        for index in range(limit):
            if ids[index] != again[index]:
                first = index
                break
        if first is None:
            first = limit
    return {
        "tokens": len(ids),
        "decode_matches_text": exact_text,
        "retokenizes": exact_ids,
        "first_mismatch": first,
        "length_delta": None if exact_ids else len(again) - len(ids),
    }


def pack(tokenizer, prompt: str, answer: str, eos_id: int) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    with_eos = answer_ids + [eos_id]
    room = MAX_LENGTH - len(prompt_ids)
    kept = with_eos[:room]
    loss_ids = kept
    return {
        "prompt_tokens": len(prompt_ids),
        "document_tokens": len(answer_ids),
        "document_plus_eos": len(with_eos),
        "supervised_completion_tokens": len(kept),
        "sequence_tokens": len(prompt_ids) + len(kept),
        "truncated": len(with_eos) > len(kept),
        "eos_in_loss": eos_id in loss_ids,
        "eos_is_last": bool(kept) and kept[-1] == eos_id,
        "eos_after_truncated_text": len(with_eos) > len(kept) and bool(kept) and kept[-1] == eos_id,
        "loss_token_ids_head": loss_ids[:0],
        "special_in_loss": loss_ids,
        "prompt_ids": prompt_ids,
        "kept": kept,
    }


def summarize(rows: list[dict], key: str) -> dict:
    values = sorted(row[key] for row in rows)
    n = len(values)
    return {
        "min": values[0],
        "median": values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2,
        "max": values[-1],
        "mean": round(sum(values) / n, 2),
        "values": values,
    }


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    eos_id = tokenizer.eos_token_id
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
    pad_id = tokenizer.pad_token_id
    special = {
        "eos_token": tokenizer.eos_token,
        "eos_id": eos_id,
        "eot_id": eot_id,
        "end_of_text_id": end_id,
        "pad_id": pad_id,
        "bos_id": tokenizer.bos_token_id,
        "eos_equals_eot": eos_id == eot_id,
        "pad_equals_eos": pad_id == eos_id,
    }
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    line_of = {row["id"]: row.get("source_line") for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    reports = {"special_tokens": special, "datasets": {}}
    for name, path in DATASETS.items():
        pairs = read_jsonl(path)
        sides = []
        for pair in pairs:
            prompt = chat(tokenizer, pair["prompt"])
            source = None
            source_line = pair.get("source_line") or line_of.get(pair["id"])
            if source_line in cleaned:
                source = cleaned[source_line].get("content") or ""
            for side in ("chosen", "rejected"):
                packed = pack(tokenizer, prompt, pair[side], eos_id)
                loss_ids = packed.pop("special_in_loss")
                prompt_ids = packed.pop("prompt_ids")
                kept = packed.pop("kept")
                body = kept[:-1] if kept and kept[-1] == eos_id else kept
                span = tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                span_again = tokenizer(span, add_special_tokens=False)["input_ids"]
                counts = Counter(loss_ids)
                user_eot_in_prompt = prompt_ids.count(eot_id)
                sides.append({
                    "id": pair["id"],
                    "side": side,
                    **packed,
                    "full_sequence_tokens": packed["prompt_tokens"] + packed["document_plus_eos"],
                    "loss_contains_pad": pad_id in loss_ids if pad_id is not None else False,
                    "loss_contains_bos": tokenizer.bos_token_id in loss_ids,
                    "loss_eot_count": counts[eot_id],
                    "loss_end_of_text_count": counts[end_id],
                    "prompt_eot_count": user_eot_in_prompt,
                    "prompt_eot_supervised": False,
                    "span_retokenizes": span_again == body,
                    "span_length_delta": len(span_again) - len(body),
                    "document_retoken": retoken_report(tokenizer, pair[side]),
                    "ending": ending_class(pair[side], source if side == "chosen" else None),
                    "supervised_span_ending": ending_class(span, None),
                })
                # The loss mask starts at the first completion token. Prompt eot stays outside it.
                if user_eot_in_prompt and eot_id in prompt_ids:
                    last_prompt_eot = max(index for index, token in enumerate(prompt_ids) if token == eot_id)
                    sides[-1]["prompt_eot_supervised"] = last_prompt_eot >= len(prompt_ids)
        chosen = [row for row in sides if row["side"] == "chosen"]
        rejected = [row for row in sides if row["side"] == "rejected"]
        reports["datasets"][name] = {
            "pairs": len(pairs),
            "chosen_document_tokens": summarize(chosen, "document_tokens"),
            "rejected_document_tokens": summarize(rejected, "document_tokens"),
            "chosen_prompt_tokens": summarize(chosen, "prompt_tokens"),
            "chosen_supervised": summarize(chosen, "supervised_completion_tokens"),
            "rejected_supervised": summarize(rejected, "supervised_completion_tokens"),
            "chosen_full_sequence": summarize(chosen, "full_sequence_tokens"),
            "rejected_full_sequence": summarize(rejected, "full_sequence_tokens"),
            "chosen_truncated": sum(row["truncated"] for row in chosen),
            "rejected_truncated": sum(row["truncated"] for row in rejected),
            "chosen_eos_in_loss": sum(row["eos_in_loss"] for row in chosen),
            "rejected_eos_in_loss": sum(row["eos_in_loss"] for row in rejected),
            "eos_after_truncated_text": sum(row["eos_after_truncated_text"] for row in sides),
            "pad_in_loss": sum(row["loss_contains_pad"] for row in sides),
            "bos_in_loss": sum(row["loss_contains_bos"] for row in sides),
            "end_of_text_in_loss": sum(row["loss_end_of_text_count"] > 0 for row in sides),
            "span_retoken_failures": sum(not row["span_retokenizes"] for row in sides),
            "rows": sides,
        }
        ceiling = max(row["full_sequence_tokens"] for row in chosen)
        reports["datasets"][name]["smallest_ceiling_for_every_chosen"] = ceiling
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "sequence_audit.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    original = reports["datasets"]["original"]
    nonfinal = [
        row["id"] for row in original["rows"]
        if row["side"] == "chosen" and row["eos_in_loss"] and not row["ending"]["sentence_final"]
    ]
    print("special", special["eos_equals_eot"], special["eos_token"], "nonfinal_eos", nonfinal)
    print("ceilings", {name: item["smallest_ceiling_for_every_chosen"] for name, item in reports["datasets"].items()})
    print("chosen_trunc", {name: item["chosen_truncated"] for name, item in reports["datasets"].items()})


if __name__ == "__main__":
    main()
