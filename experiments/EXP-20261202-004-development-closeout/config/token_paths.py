"""Compare chat-template token paths without loading model weights."""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
INSTRUCTION = "Write an X post in the style of Jason Lemkin about: keeping customers after the first renewal"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    messages = [{"role": "user", "content": INSTRUCTION}]
    direct = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    direct_ids = list(direct["input_ids"] if hasattr(direct, "keys") else direct)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    plain = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    legacy = tokenizer(rendered, add_special_tokens=True)["input_ids"]
    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id
    report = {
        "bos_token_id": bos,
        "eos_token_id": eos,
        "special_tokens_map_keys": sorted((tokenizer.special_tokens_map or {}).keys()),
        "direct_len": len(direct_ids),
        "training_pack_len": len(plain),
        "legacy_eval_len": len(legacy),
        "direct_equals_training_pack": direct_ids == plain,
        "legacy_prefix": legacy[:4],
        "direct_prefix": direct_ids[:4],
        "legacy_has_extra_bos": legacy[:2] == [bos, bos] if bos is not None else None,
        "rendered_starts_with_bos_text": rendered.startswith(tokenizer.bos_token or "\u0000"),
        "generation_config_eos": None,
    }
    config_path = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots" / REVISION / "generation_config.json"
    if config_path.is_file():
        report["generation_config_eos"] = json.loads(config_path.read_text(encoding="utf-8")).get("eos_token_id")
    destination = Path(__file__).resolve().parents[1] / "metrics/token_paths.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
