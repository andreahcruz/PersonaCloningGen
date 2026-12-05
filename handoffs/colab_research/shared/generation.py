"""Portable checkpoint-250 load path for Colab.

The frozen adapter config records a workstation snapshot path. This module
copies the inference files and rewrites that field only in the copy.
The experiment directory is not modified.

The historical loader in host_finetune.checkpoint250_pipeline uses Unsloth
and refuses to run unless that workstation snapshot exists. Use this module
on Colab. A successful load here is still not the Unsloth training stack.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from shared.artifacts import (
    ADAPTER_SHA256,
    BASE_MODEL_ID,
    BASE_REVISION,
    INFERENCE_FILES,
    checkpoint_dir,
    sha256_file,
)

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
TARGET_MODULES = [
    "up_proj",
    "q_proj",
    "v_proj",
    "k_proj",
    "o_proj",
    "gate_proj",
    "down_proj",
]


def prepare_portable_adapter(destination: Path) -> Path:
    """Copy inference files and point the copy at the Hugging Face revision."""
    source = checkpoint_dir()
    destination.mkdir(parents=True, exist_ok=True)
    for name in INFERENCE_FILES:
        src = source / name
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint 250 is missing {name}")
        shutil.copy2(src, destination / name)
    config_path = destination / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if int(config.get("r")) != LORA_R or int(config.get("lora_alpha")) != LORA_ALPHA:
        raise ValueError("Copied adapter config does not match r=16, alpha=32.")
    config["base_model_name_or_path"] = BASE_MODEL_ID
    config["revision"] = BASE_REVISION
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    copied_hash = sha256_file(destination / "adapter_model.safetensors")
    if copied_hash != ADAPTER_SHA256:
        raise ValueError("Copied adapter weights do not match the retained SHA-256.")
    return destination


def load_checkpoint_250(work_dir: Path, max_seq_length: int = 4096):
    """Load the 4-bit base model and the copied adapter. Requires a GPU stack.

    Returns (model, tokenizer, note). The note records that this is the
    Transformers/PEFT load, not a replay of the Unsloth trainer.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this process. Checkpoint 250 was not loaded. "
            "This result is UNVERIFIED for Colab GPU inference."
        )
    adapter = prepare_portable_adapter(work_dir / "adapter")
    compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_REVISION,
        quantization_config=quantization,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    note = {
        "loader": "transformers+peft+bitsandbytes",
        "base_model": BASE_MODEL_ID,
        "revision": BASE_REVISION,
        "adapter_sha256": ADAPTER_SHA256,
        "max_seq_length_requested": max_seq_length,
        "historical_loader": "host_finetune.checkpoint250_pipeline.load_adapter",
        "limitation": "This load does not reproduce the Unsloth training kernel.",
    }
    return model, tokenizer, note


def smoke_decode(model, tokenizer, prompt: str = "Write one short sentence about a startup.", max_new_tokens: int = 16) -> str:
    import torch

    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True)
