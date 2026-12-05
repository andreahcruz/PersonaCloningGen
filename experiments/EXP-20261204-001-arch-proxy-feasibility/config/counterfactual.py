"""Swap one planted fact and check whether the trained adapters use it.

This separates context-following from retrieval quality. The fact is fictional
and appears only in the user message.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))

from bench_train import REPOS, load_unsloth  # noqa: E402

CASES = [
    ("blog", "4 million", "Write a blog post about a company that just told me its ARR is $4 million."),
    ("blog", "40 million", "Write a blog post about a company that just told me its ARR is $40 million."),
    ("linkedin", "4 million", "Write a LinkedIn post about a company that just told me its ARR is $4 million."),
    ("linkedin", "40 million", "Write a LinkedIn post about a company that just told me its ARR is $40 million."),
    ("x", "4 million", "Write an X post about a company that just told me its ARR is $4 million."),
    ("x", "40 million", "Write an X post about a company that just told me its ARR is $40 million."),
]
MAX_NEW = {"x": 80, "linkedin": 180, "blog": 240}


def messages(medium: str, request: str) -> list[dict]:
    return [
        {"role": "system", "content": f"Medium: {medium}."},
        {"role": "user", "content": request},
    ]


def main() -> None:
    import torch
    from unsloth import FastLanguageModel

    model_key = sys.argv[1]
    precision = sys.argv[2]
    model, tokenizer, _load, _adapter = load_unsloth(REPOS[model_key], precision, 2048, True, 29804)
    FastLanguageModel.for_inference(model)
    adapter_root = EXP / "raw/adapters" / model_key
    trained = sorted(path for path in adapter_root.glob("step_*") if path.name != "step_0000" and (path / "adapter_config.json").is_file())
    if not trained:
        raise SystemExit(f"missing adapter for {model_key}")
    model.load_adapter(str(trained[-1]), adapter_name="proxy")
    model.set_adapter("proxy")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    out_path = EXP / "raw/counterfactual.jsonl"
    for medium, fact, request in CASES:
        encoded = tokenizer.apply_chat_template(messages(medium, request), tokenize=True, add_generation_prompt=True, return_dict=True)
        ids = encoded["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        tokens = torch.tensor([ids], device=model.device)
        output = model.generate(input_ids=tokens, max_new_tokens=MAX_NEW[medium], do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id)
        new_ids = output[0, tokens.shape[1]:].tolist()
        if tokenizer.eos_token_id in new_ids:
            new_ids = new_ids[: new_ids.index(tokenizer.eos_token_id)]
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        other = "40 million" if fact == "4 million" else "4 million"
        row = {
            "model": model_key,
            "medium": medium,
            "fact": fact,
            "mentions_fact": fact in text or fact.replace(" ", "") in text.replace(",", ""),
            "mentions_other": other in text,
            "new_tokens": len(new_ids),
            "text": text,
        }
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps({key: value for key, value in row.items() if key != "text"}), flush=True)


if __name__ == "__main__":
    main()
