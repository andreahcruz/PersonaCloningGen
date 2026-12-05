"""Four bounded architecture checks. Does not train."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose

EXP = Path(__file__).resolve().parents[1]
RUNS = EXP / "raw/runs.jsonl"


def prior(adapter: str, key: str) -> str:
    for line in RUNS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["adapter"] == adapter and row["key"] == key and row.get("setting") == "ladder":
            return row["answer"]
    raise SystemExit(f"missing draft {adapter} {key}")


def store(model, tokenizer, name: str, key: str, setting: str, messages: list[dict], ceiling: int, penalty: float) -> None:
    result = diagnose.generate(model, tokenizer, messages, 2986620, ceiling, penalty, True, False)
    row = {"adapter": name, "key": key, "setting": setting, "kind": "modular", **result}
    with RUNS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"adapter": name, "key": key, "setting": setting, "tokens": result["tokens"]}), flush=True)


def main() -> None:
    tokenizer = diagnose.AutoTokenizer.from_pretrained(diagnose.PINNED, revision=diagnose.REVISION, local_files_only=True)
    draft = prior("pass2", "blog-fact")
    post = prior("pass2", "x-topic")
    base = diagnose.load(tokenizer, "base")
    store(base, tokenizer, "base", "blog-fact", "edit-pass2", [
        {"role": "system", "content": "Edit only the facts. Keep the surrounding sentences. Required facts: Vesper Lane has $6.4 million ARR and 11 customers. Remove dollar amounts that were not supplied. Do not add a funding round or a valuation."},
        {"role": "user", "content": draft},
    ], 320, 1.0)
    store(base, tokenizer, "base", "blog-fact", "persona-system", [
        {"role": "system", "content": "Write in Jason Lemkin's SaaStr voice: short sentences, direct address, concrete SaaS metrics, no hashtags."},
        {"role": "user", "content": "Write a short blog post. Use the supplied figures. Vesper Lane has $6.4 million ARR and 11 customers."},
    ], 256, 1.15)
    del base
    diagnose.torch.cuda.empty_cache()
    model = diagnose.load(tokenizer, "pass2")
    store(model, tokenizer, "pass2", "blog-fact", "from-plan", [
        {"role": "user", "content": "Write a short blog post in the style of Jason Lemkin. Use only these required facts and no other dollar amount: Vesper Lane has $6.4 million ARR. Vesper Lane has 11 customers."},
    ], 256, 1.15)
    store(model, tokenizer, "pass2", "blog-fact", "forced-first-sentence", [
        {"role": "user", "content": "The first sentence must be exactly: Vesper Lane has $6.4 million ARR. Then add a short comment in the style of Jason Lemkin. Do not state a different ARR."},
    ], 256, 1.15)
    store(model, tokenizer, "pass2", "x-topic", "shorten", [
        {"role": "user", "content": "Rewrite the post below in the same voice in under 280 characters. Do not add facts.\n\n" + post},
    ], 80, 1.15)
    store(model, tokenizer, "pass2", "blog-plain", "sample-1.0", [
        {"role": "user", "content": "Write a blog post in the style of Jason Lemkin about: why a founder should stay on the first sales calls"},
    ], 256, 1.0)


if __name__ == "__main__":
    main()
