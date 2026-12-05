"""Development-panel generation. Does not read or write the DEC-049 ledger.

Run only when the GPU is free. One adapter per process.
"""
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP / "config"))
from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess
from render_context import optional_medium_payload, render
from host_finetune.voice_distance import style_distance

PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
DPO = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
EXPECTED = {
    "pass2": "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
    "dpo735": "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43",
}
PROFILES = json.loads(
    (ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8")
)
STYLE = {medium: PROFILES[key]["style"] for medium, key in (
    ("blog", "train_blog_excluding_panel"), ("x", "train_x"), ("linkedin", "train_linkedin"),
    ("dear_saastr", "train_blog_excluding_panel"), ("qa", "train_blog_excluding_panel"),
    ("opening", "train_blog_excluding_panel"), ("continuation", "train_blog_excluding_panel"),
)}
LEDGER = EXP / "raw/development_generations.jsonl"


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def nvidia_used() -> float:
    import subprocess
    used, _total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")]
    return used


def load_rows(name: str) -> list[dict]:
    paths = {
        "panel": EXP / "raw/development_panel.jsonl",
        "panel-context": EXP / "raw/development_panel.jsonl",
        "grounding": EXP / "GROUNDED_DEVELOPMENT_BENCHMARK.jsonl",
        "grounding-schema": EXP / "GROUNDED_SCHEMA_BENCHMARK.jsonl",
    }
    path = paths[name]
    seed_base = 298800 if name.startswith("panel") else 298900
    rows = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        row["seed"] = seed_base + index
        row["request_id"] = row.get("source_document_id") or row.get("id")
        rows.append(row)
    return rows


def adapter_path(name: str) -> Path | None:
    if name == "base":
        return None
    if name == "pass2":
        return PASS2
    if name == "dpo735":
        return DPO
    return EXP / "raw" / Path(name)


def main() -> None:
    if len(sys.argv) not in {3, 4}:
        raise SystemExit("usage: generate_development.py <panel|panel-context|grounding|grounding-schema> <adapter> [medium]")
    panel_name, adapter_name = sys.argv[1], sys.argv[2]
    medium_filter = sys.argv[3] if len(sys.argv) == 4 else ""
    if dir_hash(PASS2) != EXPECTED["pass2"] or dir_hash(DPO) != EXPECTED["dpo735"]:
        raise SystemExit("frozen hash mismatch")
    if nvidia_used() > 8000:
        raise SystemExit("GPU already has a large allocation")
    rows = load_rows(panel_name)
    if medium_filter:
        rows = [row for row in rows if row.get("medium") == medium_filter]
    done = set()
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.strip():
                old = json.loads(line)
                done.add((old.get("panel"), old.get("adapter"), old.get("request_id")))
    pending = [row for row in rows if (panel_name, adapter_name, row["request_id"]) not in done]
    if not pending:
        print(json.dumps({"status": "already_complete", "adapter": adapter_name, "panel": panel_name}))
        return
    path = adapter_path(adapter_name)
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = base if path is None else PeftModel.from_pretrained(base, str(path))
    model.eval()
    eos_ids = sorted(EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()))
    model_hash = "base:" + REVISION if path is None else dir_hash(path)
    for index, row in enumerate(pending, start=1):
        if panel_name == "panel-context":
            messages = render(optional_medium_payload(row["medium"], row["prompt"]))
        elif panel_name == "grounding-schema":
            messages = render(row["context_payload"])
            if messages != row["rendered_messages"]:
                raise SystemExit("stored grounding render does not match render()")
        else:
            messages = [{"role": "user", "content": row["prompt"]}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        prompt_ids = [int(token) for token in ids[0].tolist()]
        if prompt_ids[0] != 128000 or prompt_ids.count(128000) != 1:
            raise SystemExit("template is not the single-BOS direct path")
        prompt_len = int(ids.shape[1])
        budget = LIMIT - prompt_len
        random.seed(row["seed"])
        torch.manual_seed(row["seed"])
        torch.cuda.manual_seed_all(row["seed"])
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                input_ids=ids.to(model.device),
                max_new_tokens=budget,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_ids = [int(token) for token in output[0][prompt_len:].tolist()]
        hit_ceiling = len(new_ids) >= budget
        stop = "eos" if new_ids and new_ids[-1] in EOS else "length"
        answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        scored = assess(row["medium"], answer, stop_reason=stop, hit_ceiling=hit_ceiling)
        limit = CHAR_LIMITS.get(row["medium"])
        distance = style_distance(answer, STYLE.get(row["medium"]))
        record = {
            "panel": panel_name,
            "independent": False,
            "adapter": adapter_name,
            "model_hash": model_hash,
            "request_id": row["request_id"],
            "medium": row["medium"],
            "seed": row["seed"],
            "prompt": row["prompt"],
            "answer": answer,
            "required_amounts": row.get("required_amounts") or [],
            "forbidden_amounts": row.get("forbidden_amounts") or [],
            "prompt_tokens": prompt_len,
            "output_budget": budget,
            "tokens": len(new_ids),
            "stop_reason": stop,
            "hit_ceiling": hit_ceiling,
            "finished": scored["finished"],
            "characters": scored["characters"],
            "platform_ok": True if limit is None else scored["characters"] <= limit,
            "style_distance": None if distance is None else round(distance, 4),
            "seconds": round(time.perf_counter() - started, 3),
            "evaluator": EVALUATOR_VERSION,
            "decoding": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "limit": LIMIT},
        }
        with LEDGER.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{index}/{len(pending)} {adapter_name} {row['request_id']} finished={scored['finished']}", flush=True)


if __name__ == "__main__":
    main()
