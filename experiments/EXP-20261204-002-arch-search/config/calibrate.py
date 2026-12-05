"""See whether 3B actually stops, and how long a real post takes to generate.

Uses the end-of-turn token as a stop id. A repeated 8-gram also stops the
row and is recorded as repetition, not as a finished post.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from bench_train import REPOS, load_unsloth  # noqa: E402

ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
CAPS = {"x": 160, "linkedin": 768, "blog": 1792}


def stop_ids(tokenizer) -> list[int]:
    ids = {int(tokenizer.eos_token_id)}
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0:
        ids.add(eot)
    return sorted(ids)


def repeated(token_ids: list[int]) -> bool:
    if len(token_ids) < 24:
        return False
    window = token_ids[-48:]
    grams = {}
    for index in range(len(window) - 7):
        gram = tuple(window[index:index + 8])
        grams[gram] = grams.get(gram, 0) + 1
        if grams[gram] >= 3:
            return True
    return False


def pick() -> list[dict]:
    wanted = {"blog": 2, "linkedin": 2, "x": 2}
    found = {medium: [] for medium in wanted}
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != "validation":
                continue
            medium = row.get("source")
            if medium not in wanted or len(found[medium]) >= wanted[medium]:
                continue
            title = (row.get("title") or "").strip()
            body = (row.get("body") or "").strip()
            if medium == "blog" and title:
                request = f"Write a blog post about: {title}"
            else:
                words = body.split()[:12]
                label = {"x": "an X post", "linkedin": "a LinkedIn post"}[medium]
                request = f"Write {label} about: {' '.join(words)}"
            found[medium].append({
                "id": row.get("id"),
                "medium": medium,
                "request": request,
                "source_words": len(body.split()),
            })
            if all(len(found[medium]) >= count for medium, count in wanted.items()):
                break
    return [row for medium in ("x", "linkedin", "blog") for row in found[medium]]


def main() -> None:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch

    rows = pick()
    model, tokenizer, load_seconds, _adapter = load_unsloth(REPOS["3b"], "bf16", 4096, True, 29805)
    FastLanguageModel.for_inference(model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stops = stop_ids(tokenizer)
    out = []
    for row in rows:
        messages = [
            {"role": "system", "content": f"Medium: {row['medium']}."},
            {"role": "user", "content": row["request"]},
        ]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
        ids = encoded["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        prompt = torch.tensor([ids], device=model.device)
        cap = CAPS[row["medium"]]
        started = time.perf_counter()
        generated = model.generate(
            input_ids=prompt,
            max_new_tokens=cap,
            do_sample=False,
            use_cache=True,
            pad_token_id=int(tokenizer.pad_token_id),
            eos_token_id=stops,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        new_ids = generated[0, prompt.shape[1]:].tolist()
        hit_eos = bool(new_ids) and new_ids[-1] in stops
        if hit_eos:
            new_ids = new_ids[:-1]
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        record = {
            **row,
            "prompt_tokens": len(ids),
            "new_tokens": len(new_ids),
            "hit_eos": hit_eos,
            "hit_cap": (not hit_eos) and len(new_ids) >= cap - 1,
            "repetition": repeated(new_ids),
            "seconds": round(elapsed, 3),
            "tokens_per_s": round(len(new_ids) / elapsed, 2) if elapsed else 0,
            "chars": len(text),
            "words": len(text.split()),
            "load_seconds": round(load_seconds, 3),
            "stop_ids": stops,
            "text": text[:1500],
        }
        out.append(record)
        print(json.dumps({key: value for key, value in record.items() if key != "text"}), flush=True)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
