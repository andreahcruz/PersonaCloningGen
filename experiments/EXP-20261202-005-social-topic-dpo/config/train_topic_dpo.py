"""One topic-adherence DPO pass from a preserved copy of step 735.

The original step-735 directory and the pass-2 adapter are hashed and never written.
The reference policy is step 735. The optimizer starts fresh.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 2048
EOT = 128009
BETA = 0.1
LR = 2e-7
START = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
EXPECTED = {
    START: "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43",
    PASS2: "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
}


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def verify_frozen() -> None:
    for path, expected in EXPECTED.items():
        found = dir_hash(path)
        if found != expected:
            raise SystemExit(f"hash mismatch for {path}: {found}")


def assert_inside_experiment(path: Path) -> None:
    resolved = path.resolve()
    if EXP.resolve() not in resolved.parents and resolved != EXP.resolve():
        raise SystemExit(f"refusing to write outside the experiment: {path}")
    if resolved == START.resolve() or START.resolve() in resolved.parents:
        raise SystemExit("refusing to write the original step 735")


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def pack_text(tokenizer, prompt: str, answer: str) -> dict | None:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
    )
    prompt_ids = list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [EOT]
    item = {"input_ids": prompt_ids + answer_ids, "prompt_len": len(prompt_ids), "supervised": len(answer_ids)}
    if len(item["input_ids"]) > LIMIT:
        return None
    return item


def logprob(model, batch: dict) -> torch.Tensor:
    ids = torch.tensor([batch["input_ids"]], device=model.device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, :-1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    target = ids[:, 1:]
    token_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return token_lp[0, batch["prompt_len"] - 1:].sum()


def load_pairs(tokenizer) -> tuple[list[dict], list[dict]]:
    packed = []
    dropped = []
    with (EXP / "SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            chosen = pack_text(tokenizer, row["prompt"], row["chosen"])
            rejected = pack_text(tokenizer, row["prompt"], row["rejected"])
            if chosen is None or rejected is None:
                dropped.append({"id": row["id"], "reason": "sequence_over_2048"})
                continue
            packed.append({
                "id": row["id"], "category": row["category"], "medium": row["medium"],
                "topic": row["topic"], "angle_id": row["angle_id"],
                "chosen_source": row["chosen_source"], "rejected_source": row["rejected_source"],
                "chosen_group": row.get("chosen_group"), "chosen": chosen, "rejected": rejected,
            })
    return packed, dropped


def nvidia_used() -> float:
    used, _total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")]
    return used


def save_adapter(model, path: Path) -> None:
    assert_inside_experiment(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)


def main() -> None:
    verify_frozen()
    command = sys.argv[1] if len(sys.argv) > 1 else "count"
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    data, dropped = load_pairs(tokenizer)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    print(json.dumps({"packed": len(data), "dropped": dropped, "lr": LR, "beta": BETA}), flush=True)
    if command == "count":
        return
    if command != "train":
        raise SystemExit("use count or train")
    ref_path = EXP / "metrics/dpo_reference.jsonl"
    marker = EXP / "metrics/dpo_reference_start.txt"
    identity = str(START.resolve()) + "|" + "|".join(row["id"] for row in data)
    refs = {}
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == identity and ref_path.is_file():
        with ref_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    refs[row["id"]] = row
    if len(refs) < len(data):
        base = load_base()
        model = PeftModel.from_pretrained(base, str(START))
        model.eval()
        with ref_path.open("w", encoding="utf-8") as handle:
            for index, row in enumerate(data, start=1):
                with torch.inference_mode():
                    record = {
                        "id": row["id"],
                        "chosen": float(logprob(model, row["chosen"])),
                        "rejected": float(logprob(model, row["rejected"])),
                    }
                refs[row["id"]] = record
                handle.write(json.dumps(record) + "\n")
                if index % 25 == 0 or index == len(data):
                    print(json.dumps({"reference": index, "of": len(data)}), flush=True)
        marker.write_text(identity, encoding="utf-8")
        model.unload()
        del model
        torch.cuda.empty_cache()
        verify_frozen()
    resume = EXP / "raw/dpo/resume"
    done = 0
    resume_meta = resume / "resume_step.json"
    if resume_meta.is_file():
        meta = json.loads(resume_meta.read_text(encoding="utf-8"))
        if meta.get("start") == str(START) and meta.get("experiment") == EXP.name:
            done = int(meta["step"])
    log_path = EXP / "metrics/dpo.jsonl"
    if log_path.is_file() and done == 0:
        log_path.unlink()
    weights = resume if done and (resume / "adapter_config.json").is_file() else START
    if weights != START:
        assert_inside_experiment(weights)
    base = load_base()
    model = PeftModel.from_pretrained(base, str(weights), is_trainable=True)
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    if weights == resume and (resume / "optimizer.pt").is_file():
        optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu"))
    elif weights == START:
        pass
    saves = {max(1, int(round(len(data) * fraction))) for fraction in (0.25, 0.50, 0.75, 1.0)}
    started = time.time()
    peak = 0.0
    for index, row in enumerate(data, start=1):
        if index <= done:
            continue
        optimizer.zero_grad(set_to_none=True)
        ref = refs[row["id"]]
        with torch.inference_mode():
            chosen_value = float(logprob(model, row["chosen"]))
            rejected_value = float(logprob(model, row["rejected"]))
        margin_value = BETA * ((chosen_value - ref["chosen"]) - (rejected_value - ref["rejected"]))
        weight = float(torch.sigmoid(torch.tensor(-margin_value))) * BETA
        chosen_lp = logprob(model, row["chosen"])
        (-weight * chosen_lp).backward()
        del chosen_lp
        rejected_lp = logprob(model, row["rejected"])
        (weight * rejected_lp).backward()
        del rejected_lp
        grad = torch.nn.utils.clip_grad_norm_(params, 0.3)
        optimizer.step()
        torch.cuda.empty_cache()
        loss_value = float(-torch.nn.functional.logsigmoid(torch.tensor(margin_value)))
        used = nvidia_used()
        peak = max(peak, used)
        record = {
            "step": index, "loss": round(loss_value, 4), "margin": round(margin_value, 4),
            "category": row["category"], "medium": row["medium"], "topic": row["topic"],
            "chosen_tokens": row["chosen"]["supervised"], "rejected_tokens": row["rejected"]["supervised"],
            "grad_norm": round(float(grad), 4), "lr": LR, "beta": BETA,
            "dedicated_used_mib": used,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if index % 25 == 0 or index == len(data):
            print(json.dumps(record), flush=True)
        if not math.isfinite(record["loss"]):
            raise SystemExit("stop: loss")
        if index in saves or index % 50 == 0:
            if index in saves:
                save_adapter(model, EXP / "raw/dpo" / f"step_{index:04d}")
            save_adapter(model, resume)
            torch.save(optimizer.state_dict(), resume / "optimizer.pt")
            (resume / "resume_step.json").write_text(json.dumps({
                "step": index, "start": str(START), "experiment": EXP.name, "lr": LR,
            }), encoding="utf-8")
    verify_frozen()
    exposure = {
        "executed_pairs": len(data),
        "packing_exclusions": dropped,
        "by_medium": dict(Counter(row["medium"] for row in data)),
        "by_category": dict(Counter(row["category"] for row in data)),
        "unique_chosen_groups": len({row["chosen_group"] for row in data}),
        "chosen_tokens": sum(row["chosen"]["supervised"] for row in data),
        "rejected_tokens": sum(row["rejected"]["supervised"] for row in data),
        "minutes": round((time.time() - started) / 60, 2),
        "peak_memory_mib": peak,
        "learning_rate": LR,
        "beta": BETA,
    }
    (EXP / "metrics/training_exposure.json").write_text(json.dumps(exposure, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", **exposure}), flush=True)


if __name__ == "__main__":
    main()
