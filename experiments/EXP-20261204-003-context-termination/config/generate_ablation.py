"""Generate the new cross-context, matched-step, and fact-swap prompts.

Reused round-1 rows are not regenerated. The run is resumable from
raw/generations.jsonl. One 3B model stays loaded.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261204-002-arch-search"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PREV / "config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261203-002-medium-alignment/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from bench_train import REPOS, load_unsloth  # noqa: E402
from render_context import render  # noqa: E402
from train_search import generate_chunk  # noqa: E402

CAP = 2048
SEED = 29805
EOT = 128009
OUT = EXP / "raw/generations.jsonl"
ADAPTERS = ("joint__none__p0s0f0", "joint__dense__p0s0f0")
MEDIUM_REQUEST = {
    "blog": "Write a blog post about whether Northwind Analytics should hire more salespeople.",
    "linkedin": "Write a LinkedIn post about whether Northwind Analytics should hire more salespeople.",
    "x": "Write an X post about whether Northwind Analytics should hire more salespeople.",
}


def gpu_peak(stop: threading.Event, peaks: list[float]) -> None:
    while not stop.is_set():
        try:
            text = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            )
            peaks.append(float(text.strip().splitlines()[0]))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        stop.wait(5)


def done_keys() -> set[tuple]:
    found = set()
    if not OUT.is_file():
        return found
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found.add((row["study"], row["adapter_id"], row.get("prompt_config"), row.get("prompt_id"), row.get("fact"), row.get("value"), row["step"]))
    return found


def append(rows: list[dict]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def prompts_for(config_id: str) -> dict[str, dict]:
    rows = json.loads((PREV / "raw/eval_round1" / f"{config_id}.json").read_text(encoding="utf-8"))
    return {row["id"]: row for row in rows}


def encode_messages(tokenizer, messages: list[dict]) -> dict:
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return {"input_ids": list(ids), "prompt_len": len(ids)}


def fact_text(arr: str, growth: str, team: str) -> str:
    return (
        "Northwind Analytics is a fictional company created for this check. "
        f"Annual recurring revenue is ${arr} million. "
        f"Year-over-year growth is {growth} percent. "
        f"The sales team has {team} people."
    )


def counterfactual_jobs(tokenizer) -> list[dict]:
    from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS

    specs = []
    for fact, pairs in (
        ("arr", (("4", "15", "3"), ("40", "15", "3"))),
        ("team", (("4", "15", "3"), ("4", "15", "30"))),
        ("growth", (("4", "15", "3"), ("4", "65", "3"))),
    ):
        for arr, growth, team in pairs:
            value = {"arr": arr, "team": team, "growth": growth}[fact]
            specs.append((fact, value, fact_text(arr, growth, team)))
    jobs = []
    for adapter in ADAPTERS:
        for fact, value, text in specs:
            mediums = ("blog",) if fact == "growth" else ("blog", "linkedin", "x")
            for medium in mediums:
                contract = {"medium": medium}
                if medium in PLATFORM_CHAR_LIMITS:
                    contract["character_limit"] = PLATFORM_CHAR_LIMITS[medium]
                messages = render({
                    "schema": "generator-context.v1",
                    "request": MEDIUM_REQUEST[medium],
                    "medium_contract": contract,
                    "persona_guidance": "",
                    "style_examples": [],
                    "factual_evidence": [{"source_id": "synthetic", "date": "unspecified", "role": "supplied", "text": text}],
                    "graph_propositions": [],
                })
                encoded = encode_messages(tokenizer, messages)
                system = next(message["content"] for message in messages if message["role"] == "system")
                jobs.append({
                    "study": "counterfactual",
                    "condition": "synthetic_evidence",
                    "recipe": fact,
                    "medium": medium,
                    "specialization": "joint",
                    "adapter_id": adapter,
                    "prompt_config": "synthetic",
                    "prompt_id": f"northwind-{fact}-{value}",
                    "fact": fact,
                    "value": value,
                    "step": "step_0032",
                    "request": MEDIUM_REQUEST[medium],
                    "system": system,
                    "evidence_texts": [text],
                    "input_ids": encoded["input_ids"],
                    "id": f"northwind-{fact}-{value}",
                })
    return jobs


def generate_group(model, tokenizer, jobs: list[dict], caps: dict, pad_id: int, stops: list[int]) -> list[dict]:
    import torch

    by_medium: dict[str, list[dict]] = {}
    for job in jobs:
        by_medium.setdefault(job["medium"], []).append(job)
    written = []
    for medium, group in by_medium.items():
        batch_size = {"x": 8, "linkedin": 4, "blog": 2}[medium]
        for start in range(0, len(group), batch_size):
            chunk = group[start:start + batch_size]
            try:
                records = generate_chunk(model, tokenizer, chunk, caps[medium], pad_id, stops)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                records = []
                for row in chunk:
                    records.extend(generate_chunk(model, tokenizer, [row], caps[medium], pad_id, stops))
            merged = []
            for job, record in zip(chunk, records):
                merged.append({
                    "study": job["study"],
                    "condition": job["condition"],
                    "recipe": job["recipe"],
                    "medium": job["medium"],
                    "specialization": job["specialization"],
                    "adapter_id": job["adapter_id"],
                    "prompt_config": job["prompt_config"],
                    "prompt_id": job["prompt_id"],
                    "fact": job.get("fact"),
                    "value": job.get("value"),
                    "step": job["step"],
                    "reused_from": None,
                    "request": record["request"],
                    "prompt_tokens": record["prompt_tokens"],
                    "new_tokens": record["new_tokens"],
                    "outcome": record["outcome"],
                    "seconds": record["seconds"],
                    "text": record["text"],
                    "system": job.get("system"),
                    "evidence_texts": job.get("evidence_texts") or [],
                })
            append(merged)
            written.extend(merged)
    return written


def probe(model, tokenizer) -> None:
    import torch
    from torch.nn.functional import log_softmax

    selected = json.loads((PREV / "raw/selected_posts.json").read_text(encoding="utf-8"))
    posts = {row["id"]: row for row in selected["eval"]["blog"][:5]}
    prompt_rows = json.loads((PREV / "raw/eval_round1/blog__none__p0s0f0.json").read_text(encoding="utf-8"))
    sequences = []
    for prompt in prompt_rows:
        post = posts[prompt["id"]]
        messages = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["request"]},
        ]
        # The stored round-1 prompt already is the rendered chat prompt. Rebuild the assistant target on top of those ids.
        prompt_ids = prompt["input_ids"]
        answer_ids = tokenizer(post["body"], add_special_tokens=False)["input_ids"] + [EOT]
        full = list(prompt_ids) + answer_ids
        if len(full) > CAP:
            # Keep the prompt and the true ending. Drop middle target tokens only when the post itself exceeds the window.
            room = CAP - len(prompt_ids)
            if room < 32:
                continue
            full = list(prompt_ids) + answer_ids[-room:]
        sequences.append({
            "id": prompt["id"],
            "prompt_len": len(prompt_ids),
            "input_ids": full,
            "fitted": len(prompt_ids) + len(answer_ids) <= CAP,
        })

    def measure(label: str) -> list[dict]:
        model.eval()
        out = []
        with torch.inference_mode():
            for seq in sequences:
                ids = torch.tensor([seq["input_ids"]], device=model.device)
                logits = model(input_ids=ids).logits[0, :-1].float()
                logp = log_softmax(logits, dim=-1)
                target_len = len(seq["input_ids"]) - seq["prompt_len"]
                cuts = []
                for frac in (0.25, 0.5, 0.75, 1.0):
                    offset = int(round(frac * (target_len - 1)))
                    index = seq["prompt_len"] + offset
                    lp = logp[index - 1]
                    eot_lp = lp[EOT]
                    cuts.append({
                        "frac": frac,
                        "index": index,
                        "actual_id": int(seq["input_ids"][index]),
                        "eot_logprob": round(float(eot_lp), 4),
                        "eot_prob": round(float(torch.exp(eot_lp)), 6),
                        "actual_logprob": round(float(lp[int(seq["input_ids"][index])]), 4),
                        "eot_rank": int((lp > eot_lp).sum().item()) + 1,
                    })
                out.append({"id": seq["id"], "checkpoint": label, "cuts": cuts})
        return out

    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    rows = []
    with model.disable_adapter():
        rows.extend(measure("base"))
    for step in ("step_0032", "step_0128"):
        state = load_file(PREV / "raw/adapters/blog__none__p0s0f0" / step / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        rows.extend(measure(step))
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/eot_probe.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"eot_probe": len(rows)}), flush=True)


def main() -> None:
    import torch
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    from unsloth import FastLanguageModel

    caps = json.loads((PREV / "metrics/generation_config.json").read_text(encoding="utf-8"))
    jobs = json.loads((EXP / "raw/jobs_pending.json").read_text(encoding="utf-8"))
    finished = done_keys()
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    peaks: list[float] = []
    stop = threading.Event()
    thread = threading.Thread(target=gpu_peak, args=(stop, peaks), daemon=True)
    thread.start()
    started = time.perf_counter()
    model, tokenizer, load_seconds, _adapter = load_unsloth(REPOS["3b"], "bf16", CAP, True, SEED)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    FastLanguageModel.for_inference(model)
    pad_id = int(tokenizer.pad_token_id)
    stops = [int(tokenizer.eos_token_id)]
    grouped: dict[tuple, list[dict]] = {}
    prompt_cache: dict[str, dict] = {}
    for job in jobs:
        key = (job["study"], job["adapter_id"], job["prompt_config"], job["prompt_id"], None, None, job["step"])
        if key in finished:
            continue
        prompt_cache.setdefault(job["prompt_config"], prompts_for(job["prompt_config"]))
        prompt = dict(prompt_cache[job["prompt_config"]][job["prompt_id"]])
        prompt.update(job)
        grouped.setdefault((job["adapter_id"], job["step"]), []).append(prompt)
    for (adapter_id, step), group in grouped.items():
        state = load_file(PREV / "raw/adapters" / adapter_id / step / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        generate_group(model, tokenizer, group, caps, pad_id, stops)
        print(json.dumps({"generated": adapter_id, "step": step, "n": len(group)}), flush=True)
    synthetic = counterfactual_jobs(tokenizer)
    pending = []
    for job in synthetic:
        key = (job["study"], job["adapter_id"], job["prompt_config"], job["prompt_id"], job["fact"], job["value"], job["step"])
        if key not in finished:
            pending.append(job)
    by_adapter: dict[str, list[dict]] = {}
    for job in pending:
        by_adapter.setdefault(job["adapter_id"], []).append(job)
    for adapter_id, group in by_adapter.items():
        state = load_file(PREV / "raw/adapters" / adapter_id / "step_0032" / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        generate_group(model, tokenizer, group, caps, pad_id, stops)
        print(json.dumps({"counterfactual": adapter_id, "n": len(group)}), flush=True)
    try:
        probe(model, tokenizer)
    except Exception as exc:
        (EXP / "metrics").mkdir(parents=True, exist_ok=True)
        (EXP / "metrics/eot_probe_error.txt").write_text(repr(exc), encoding="utf-8")
        print(json.dumps({"eot_probe_error": repr(exc)}), flush=True)
    stop.set()
    thread.join(timeout=2)
    (EXP / "metrics/generate_runtime.json").write_text(json.dumps({
        "load_seconds": round(load_seconds, 2),
        "wall_seconds": round(time.perf_counter() - started, 1),
        "peak_gpu_mib": None if not peaks else max(peaks),
        "eos_token_id": int(tokenizer.eos_token_id),
        "pad_token_id": pad_id,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"done": True, "peak_gpu_mib": None if not peaks else max(peaks)}), flush=True)


if __name__ == "__main__":
    main()
