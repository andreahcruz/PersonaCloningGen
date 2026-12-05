"""Generate development drafts. Does not train and does not open reserved sets."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
STEP735 = "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
STEP_HASH = "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43"
SCREEN = {"b-pipeline", "b-quiet", "b-annual", "b-demo"}


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def panel_b_jobs(adapter: str, name: str, extra: bool) -> list[dict]:
    panel = json.loads((EXP / "config/panel_b.json").read_text(encoding="utf-8"))
    jobs = []
    for request in panel["requests"]:
        for medium, seed in (("x", panel["seeds"]["x"]), ("linkedin", panel["seeds"]["linkedin"])):
            label = "an X" if medium == "x" else "a LinkedIn"
            jobs.append({
                "name": name, "adapter": adapter, "template": "direct", "stage": "panel_b",
                "key": request["key"] + "-" + medium, "medium": medium, "seed": seed,
                "subject": request["subject"],
                "instruction": f"Write {label} post in the style of Jason Lemkin about: {request['subject']}",
                "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15,
            })
            if extra and request["key"].removeprefix("b-") in panel["extra_seed_subjects"]:
                jobs.append({
                    **jobs[-1],
                    "key": request["key"] + "-" + medium + "-s17",
                    "seed": seed + panel["extra_seed_offset"],
                })
    return jobs


def panel_a_jobs(adapter: str, name: str) -> list[dict]:
    jobs = []
    with (EXP / "raw/panel_a_step735.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            jobs.append({
                "name": name, "adapter": adapter, "template": "direct", "stage": "panel_a",
                "key": row["key"], "medium": row["medium"], "seed": row["seed"],
                "subject": row["subject"], "instruction": row["instruction"],
                "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15,
            })
    return jobs


def select_jobs(mode: str, adapter: str | None) -> list[dict]:
    if mode == "baseline":
        return panel_b_jobs(STEP735, "step735", extra=True)
    checkpoints = sorted((EXP / "raw/dpo").glob("step_*"))
    if mode == "screen":
        jobs = []
        for path in checkpoints:
            rel = str(path.relative_to(ROOT)).replace("\\", "/")
            for row in panel_b_jobs(rel, path.name, extra=False):
                request = row["key"].rsplit("-", 1)[0]
                if request in SCREEN:
                    row["stage"] = "screen"
                    jobs.append(row)
        return jobs
    if mode == "full":
        if not adapter:
            raise SystemExit("full requires an adapter directory name under raw/dpo")
        path = EXP / "raw/dpo" / adapter
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        return panel_a_jobs(rel, adapter) + panel_b_jobs(rel, adapter, extra=True)
    raise SystemExit("mode is baseline, screen, or full")


def main() -> None:
    mode = sys.argv[1]
    adapter = sys.argv[2] if len(sys.argv) > 2 else None
    jobs = select_jobs(mode, adapter)
    destination = EXP / "raw" / f"generations_{mode}.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.is_file():
        with destination.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    done.add((row["name"], row["key"], row["seed"]))
    pending = [row for row in jobs if (row["name"], row["key"], row["seed"]) not in done]
    print(json.dumps({"mode": mode, "pending": len(pending)}), flush=True)
    if not pending:
        return
    pending.sort(key=lambda row: (row["adapter"], row["key"]))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    eos_ids = sorted(EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()))
    if 128008 in eos_ids:
        raise SystemExit("refusing to add end id 128008")
    loaded = None
    model = None
    digest = None
    for row in pending:
        if loaded != row["adapter"]:
            if model is not None:
                base = model.unload()
                torch.cuda.empty_cache()
            path = ROOT / row["adapter"]
            digest = dir_hash(path)
            if row["name"] == "step735" and digest != STEP_HASH:
                raise SystemExit("step 735 hash changed")
            model = PeftModel.from_pretrained(base, str(path))
            model.eval()
            loaded = row["adapter"]
            print(json.dumps({"loaded": row["name"], "hash": digest}), flush=True)
        messages = [{"role": "user", "content": row["instruction"]}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        ids = ids.to(model.device)
        prompt_len = int(ids.shape[1])
        if ids[0, 0].item() != 128000 or (prompt_len > 1 and ids[0, 1].item() == 128000):
            raise SystemExit("direct template does not have one beginning-of-sequence token")
        ceiling = LIMIT - prompt_len
        seed = int(row["seed"])
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                input_ids=ids, max_new_tokens=ceiling, do_sample=True,
                temperature=0.7, top_p=0.9, repetition_penalty=1.15,
                eos_token_id=eos_ids,
            )
        new_tokens = output[0, prompt_len:]
        token_ids = [int(token) for token in new_tokens.tolist()]
        hit = len(token_ids) >= ceiling
        reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos_ids else "other"
        record = dict(row)
        record.update({
            "adapter_hash": digest,
            "prompt_tokens": prompt_len,
            "prompt_prefix": [int(token) for token in ids[0, :4].tolist()],
            "output_budget": ceiling,
            "tokens": len(token_ids),
            "stop_reason": reason,
            "hit_ceiling": hit,
            "answer": tokenizer.decode(new_tokens, skip_special_tokens=True),
            "seconds": round(time.perf_counter() - started, 3),
        })
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        print(json.dumps({"name": row["name"], "key": row["key"], "stop": reason, "tokens": len(token_ids)}), flush=True)
    if model is not None:
        model.unload()


if __name__ == "__main__":
    main()
