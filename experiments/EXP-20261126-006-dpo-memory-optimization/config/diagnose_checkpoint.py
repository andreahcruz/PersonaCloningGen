"""Count decoder forwards and memory at 2048 tokens. Disposable model."""
import os
os.environ["UNSLOTH_IS_PRESENT"] = "1"

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from probe import CHECKPOINT, PINNED, backbone_and_head, chunked_logprob, enable_checkpoint, get_chunk_size, pack
from unsloth_zoo.fused_losses.cross_entropy_loss import compute_fused_ce_loss

ROOT = Path(__file__).resolve().parents[3]
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    row = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][1]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, CHECKPOINT, is_trainable=True)
    model.config.use_cache = False
    model.train()
    enable_checkpoint(model)
    layer = model.base_model.model.model.layers[0]
    calls = {"n": 0}

    def count(_module, _args, kwargs):
        calls["n"] += 1
        mask = kwargs.get("attention_mask")
        if calls["n"] == 1 and mask is not None:
            calls["mask_shape"] = list(mask.shape)
            calls["mask_dtype"] = str(mask.dtype)

    handle = layer.register_forward_pre_hook(count, with_kwargs=True)
    batch = pack(tokenizer, prompt, row["chosen"], 4096)
    torch.cuda.reset_peak_memory_stats()
    calls["n"] = 0
    with torch.no_grad():
        decoder, head = backbone_and_head(model)
        hidden = decoder(input_ids=batch["input_ids"].to(model.device), use_cache=False).last_hidden_state
        decoder_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        labels = batch["input_ids"].to(hidden.device).clone()
        labels[:, : batch["prompt_len"]] = -100
        flat_hidden = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        flat_targets = labels[:, 1:].reshape(-1)
        n_chunks = get_chunk_size(1, flat_hidden.shape[0], head.weight.shape[0], target_gb=1.5)
        torch.cuda.reset_peak_memory_stats()
        total = torch.zeros((), device=hidden.device)
        largest = 0
        for hidden_piece, target_piece in zip(torch.chunk(flat_hidden, n_chunks), torch.chunk(flat_targets, n_chunks)):
            largest = max(largest, hidden_piece.shape[0])
            piece, _ = compute_fused_ce_loss(hidden_piece, head.weight, None, target_piece, n_items=torch.ones((), device=hidden.device), shift_labels=False)
            total = total + piece
        ce_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    forward_only = {
        "calls": calls["n"],
        "decoder_peak_mib": decoder_peak,
        "ce_peak_mib": ce_peak,
        "n_chunks": int(n_chunks),
        "largest_chunk": largest,
        "logprob": float(-total),
    }
    torch.cuda.reset_peak_memory_stats()
    calls["n"] = 0
    loss = chunked_logprob(model, batch)
    after_forward = {
        "calls": calls["n"],
        "peak_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "training": layer.training,
        "checkpoint_flag": layer.gradient_checkpointing,
    }
    loss.backward()
    after_backward = {
        "calls": calls["n"],
        "peak_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "sdp": {
            "math": torch.backends.cuda.math_sdp_enabled(),
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
    }
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(True)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    calls["n"] = 0
    cudnn_loss = chunked_logprob(model, batch)
    cudnn_loss.backward()
    cudnn = {
        "calls": calls["n"],
        "peak_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "sdp": {
            "math": torch.backends.cuda.math_sdp_enabled(),
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
    }
    handle.remove()
    print({"forward_only": forward_only, "after_forward": after_forward, "after_backward": after_backward, "cudnn": cudnn, "mask": {k: calls.get(k) for k in ("mask_shape", "mask_dtype")}}, flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
