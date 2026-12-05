"""Freeze 12 termination pairs and 24 held-out diagnostics before training."""
from __future__ import annotations

import json
import re
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PAIR_FILES = [
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_checkpoint250.jsonl",
    ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_a.jsonl",
    ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_b.jsonl",
    ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/pairs.jsonl",
    ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/selected_extra.jsonl",
]
MARKERS = ("because", "although", "though", "while", "when", "if", "which", "that", "and")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def prompt_ids(tokenizer, instruction: str) -> list[int]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
    )
    return encode(tokenizer, prompt)


def interruption(tokenizer, text: str, pattern_index: int) -> dict | None:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if len(ids) < 80:
        return None
    order = MARKERS[pattern_index:] + MARKERS[:pattern_index]
    for marker in order:
        for match in re.finditer(rf"\b{marker}\b", text, flags=re.IGNORECASE):
            if match.start() < 80 or match.start() > len(text) * 0.75:
                continue
            window = text[match.end(): match.end() + 120]
            sentence_end = re.search(r"[.!?]", window)
            if sentence_end and sentence_end.start() < 18:
                continue
            words = window.split()
            if len(words) < 5:
                continue
            cut = match.end() + len(" ".join(words[:3]))
            token_index = None
            for index, (start, end) in enumerate(offsets):
                if end <= cut:
                    token_index = index + 1
                else:
                    break
            if token_index is None or token_index < 40 or token_index > len(ids) - 20:
                continue
            prefix = ids[:token_index]
            decoded = tokenizer.decode(prefix)
            if encode(tokenizer, decoded) != prefix:
                continue
            stripped = decoded.rstrip()
            if not stripped or stripped[-1] in ".!?":
                continue
            return {
                "rejected": decoded,
                "marker": marker.lower(),
                "prefix_tokens": token_index,
                "construction": f"token prefix cut after '{marker}' plus three words, before the clause finishes",
            }
    return None


def redundant(tokenizer, text: str) -> dict | None:
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
    if len(parts) < 4:
        return None
    block = parts[-1] if len(parts[-1].split()) >= 6 else " ".join(parts[-2:])
    chosen_ids = encode(tokenizer, text)
    for glue in ("\n\n", " "):
        rejected = text.rstrip() + glue + block
        rejected_ids = encode(tokenizer, rejected)
        if rejected_ids[: len(chosen_ids)] == chosen_ids and len(rejected_ids) > len(chosen_ids) + 4:
            return {
                "rejected": rejected,
                "construction": "the concluding sentence or closing pair is appended again after the stored article",
                "repeated_words": len(block.split()),
            }
    return None


def main() -> None:
    if not (EXP / "config" / "PREDECLARED_CONTRASTS.json").exists():
        raise SystemExit("contrasts were not declared")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    eos = tokenizer.eos_token_id
    blocked = set()
    prior_ids = set()
    for path in PAIR_FILES:
        for row in read_jsonl(path):
            if row.get("id"):
                blocked.add(row["id"])
                prior_ids.add(row["id"])
    development_groups = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") == "confirmation":
            continue
        if row.get("stage") == "development":
            blocked.add(row["id"])
            development_groups.add(row.get("group_id"))
    ledger = [
        row for row in read_jsonl(LEDGER)
        if row.get("source") == "blog" and row.get("split") == "train" and row.get("disposition") == "admitted"
    ]
    group_of = {row["id"]: row["group_id"] for row in ledger}
    for row in ledger:
        if row["id"] in blocked:
            development_groups.add(row["group_id"])
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    candidates = []
    for row in sorted(ledger, key=lambda item: int(item["id"].split(":")[1])):
        if row["id"] in blocked or row["group_id"] in development_groups:
            continue
        text = (cleaned[row["source_line"]].get("content") or "").strip()
        if not text:
            continue
        candidates.append((row, text))
    seen = set()
    category_a = []
    category_b = []
    for index, (row, text) in enumerate(candidates):
        if row["group_id"] in seen:
            continue
        if len(category_a) < 6:
            built = interruption(tokenizer, text, len(category_a))
            if built is None:
                continue
            category_a.append((row, text, built))
            seen.add(row["group_id"])
            continue
        if len(category_b) < 6:
            built = redundant(tokenizer, text)
            if built is None:
                continue
            category_b.append((row, text, built))
            seen.add(row["group_id"])
        if len(category_a) == 6 and len(category_b) == 6:
            break
    if len(category_a) != 6 or len(category_b) != 6:
        raise SystemExit(f"built A={len(category_a)} B={len(category_b)}")

    pairs = []
    max_tokens = 0
    for category, rows in (("premature_termination", category_a), ("appropriate_termination", category_b)):
        for row, text, built in rows:
            instruction = row["instruction"]
            prompt = prompt_ids(tokenizer, instruction)
            chosen_body = encode(tokenizer, text)
            rejected_body = encode(tokenizer, built["rejected"])
            if category == "premature_termination" and rejected_body != chosen_body[: len(rejected_body)]:
                raise SystemExit(f"prefix mismatch {row['id']}")
            if category == "appropriate_termination" and rejected_body[: len(chosen_body)] != chosen_body:
                raise SystemExit(f"continuation prefix mismatch {row['id']}")
            chosen_len = len(prompt) + len(chosen_body) + 1
            rejected_len = len(prompt) + len(rejected_body) + 1
            max_tokens = max(max_tokens, chosen_len, rejected_len)
            pairs.append({
                "id": row["id"],
                "group_id": row["group_id"],
                "title": row["title"],
                "prompt": instruction,
                "chosen": text,
                "rejected": built["rejected"],
                "category": category,
                "source_split": "train",
                "source_line": row["source_line"],
                "construction": built["construction"],
                "marker": built.get("marker"),
                "chosen_completion_tokens": len(chosen_body) + 1,
                "rejected_completion_tokens": len(rejected_body) + 1,
                "shared_prefix_tokens": len(rejected_body) if category == "premature_termination" else len(chosen_body),
                "length_ratio": round((len(chosen_body) + 1) / (len(rejected_body) + 1), 4),
                "chosen_ends_with_eot": True,
                "rejected_ends_with_eot": True,
                "eos_token_id": eos,
                "truncated": False,
            })
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "pairs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs), encoding="utf-8")
    (ROOT / "research_campaign" / "DPO_CONTROLLED_TERMINATION_PAIRS.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs), encoding="utf-8",
    )

    diagnostics = []
    overlap = []
    for row, text in candidates:
        if row["group_id"] in seen or row["id"] in {item["id"] for item in pairs}:
            continue
        if row["group_id"] in {item["group_id"] for item in diagnostics}:
            continue
        cut = interruption(tokenizer, text, len(diagnostics) % len(MARKERS))
        if cut is None:
            continue
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        interior = None
        for index, (start, end) in enumerate(offsets):
            if index < 30:
                continue
            snippet = text[max(0, end - 1): end]
            if snippet in ".!?":
                interior = index
                break
        if interior is None:
            continue
        import sys
        sys.path.insert(0, str(ROOT))
        from host_finetune.relabel_continuations import sentence_final
        unconventional = not sentence_final(text)
        diagnostics.append({
            "id": row["id"],
            "group_id": row["group_id"],
            "title": row["title"],
            "instruction": row["instruction"],
            "source_line": row["source_line"],
            "interrupted_prefix": cut["rejected"],
            "interruption_marker": cut["marker"],
            "interior_token_index": interior,
            "natural_text": text,
            "unconventional_ending": unconventional,
            "seen_in_prior_dpo_preferences": row["id"] in prior_ids,
            "may_have_been_in_checkpoint250_sft": True,
        })
        if row["id"] in prior_ids:
            overlap.append(row["id"])
        if len(diagnostics) == 24:
            break
    if len(diagnostics) < 24:
        raise SystemExit(f"diagnostics {len(diagnostics)}")
    manifest = {
        "n": len(diagnostics),
        "training_ids": [row["id"] for row in pairs],
        "overlap_with_prior_dpo_preference_ids": overlap,
        "note": "These articles can have appeared in checkpoint 250 SFT. They are held out from the 12 new preference pairs only.",
        "items": diagnostics,
    }
    (EXP / "metrics" / "diagnostic_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "research_campaign" / "DPO_TERMINATION_DIAGNOSTIC_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    summary = {
        "ceiling_tokens": max_tokens,
        "categories": {row["category"]: sum(item["category"] == row["category"] for item in pairs) for row in pairs},
        "max_chosen": max(row["chosen_completion_tokens"] for row in pairs),
        "max_rejected": max(row["rejected_completion_tokens"] for row in pairs),
        "prior_overlap_in_diagnostics": overlap,
        "training_ids": [row["id"] for row in pairs],
    }
    (EXP / "metrics" / "pair_verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
