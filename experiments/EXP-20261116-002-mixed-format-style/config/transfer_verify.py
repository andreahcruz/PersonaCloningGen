"""Point the trained base LoRA at the pinned instruct model and check that the delta is active."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PINNED_WEIGHTS = PINNED / "model.safetensors"
CHECKPOINT = Path(__file__).resolve().parents[3] / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    import torch
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    training = json.loads((EXP / "metrics" / "training.json").read_text(encoding="utf-8"))
    if training.get("status") != "PASS":
        raise RuntimeError("training did not pass")
    source = Path(training["final_checkpoint"])
    if sha256_file(source / "adapter_model.safetensors") != training["final_adapter_sha256"]:
        raise RuntimeError("final adapter hash changed")
    before_checkpoint = sha256_file(CHECKPOINT)
    before_instruct = sha256_file(PINNED_WEIGHTS)
    if before_checkpoint != EXPECTED:
        raise RuntimeError("checkpoint 250 changed before transfer")
    destination = EXP / "transfer"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    config_path = destination / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    trained_base = config.get("base_model_name_or_path")
    config["base_model_name_or_path"] = str(PINNED)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if sha256_file(destination / "adapter_model.safetensors") != training["final_adapter_sha256"]:
        raise RuntimeError("transfer copy changed the LoRA tensors")
    weights = load_file(destination / "adapter_model.safetensors")
    modules = {target: 0 for target in TARGETS}
    nonzero_b = 0
    b_count = 0
    for name, tensor in weights.items():
        for target in TARGETS:
            if f".{target}.lora_" in name:
                modules[target] += 1
        if "lora_B" in name:
            b_count += 1
            if float(tensor.float().abs().sum()) > 0:
                nonzero_b += 1
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(destination),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a blog post in the style of Jason Lemkin about: retention."}],
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        active = model(input_ids=ids).logits[0, -1, :8].float().cpu()
    model.disable_adapter_layers()
    with torch.no_grad():
        inactive = model(input_ids=ids).logits[0, -1, :8].float().cpu()
    model.enable_adapter_layers()
    delta = float((active - inactive).abs().max())
    report = {
        "status": "PASS" if delta > 0 and nonzero_b == b_count and all(modules[t] == 64 for t in TARGETS) and ids[0, 0].item() == 128000 and 128006 in ids[0].tolist() else "FAIL",
        "method": "reversible adapter application on the pinned NF4 instruct model",
        "equation": "W_merged = W_instruct + W(style|base)",
        "physically_merged": False,
        "trained_base_model_name_or_path": trained_base,
        "inference_base_model_name_or_path": str(PINNED),
        "lora_tensor_pairs": modules,
        "nonzero_lora_B": nonzero_b,
        "lora_B_count": b_count,
        "active_minus_inactive_max_abs": delta,
        "chat_template_has_header": 128006 in ids[0].tolist(),
        "adapter_sha256": sha256_file(destination / "adapter_model.safetensors"),
        "checkpoint_250_unchanged": sha256_file(CHECKPOINT) == EXPECTED,
        "instruct_weights_unchanged": sha256_file(PINNED_WEIGHTS) == before_instruct,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if not report["checkpoint_250_unchanged"] or not report["instruct_weights_unchanged"]:
        report["status"] = "FAIL"
    (EXP / "metrics" / "transfer.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
