"""Generate one blog, X, or LinkedIn draft with multitask DPO pass 2.

The adapter directory hash is checked before any model load. This script
imports transformers and peft only. It does not import unsloth.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ADAPTER = Path(__file__).resolve().parent / "adapter"
EXPECTED_HASH = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOTAL = 4096
CEILINGS = {"blog": 4096, "x": 256, "linkedin": 768}
INSTRUCTIONS = {
    "blog": "Write a blog post in the style of Jason Lemkin about: {title}",
    "x": "Write an X post in the style of Jason Lemkin about: {title}",
    "linkedin": "Write a LinkedIn post in the style of Jason Lemkin about: {title}",
}
EOS_IDS = [128001, 128008, 128009]
PAD_ID = 128009


def directory_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def require_adapter() -> None:
    weight = ADAPTER / "adapter_model.safetensors"
    if not weight.is_file():
        raise SystemExit(f"missing adapter weights: {weight}")
    head = weight.read_bytes()[:80]
    if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise SystemExit("adapter weights are a Git LFS pointer. Run: git lfs pull")
    found = directory_hash(ADAPTER)
    if found != EXPECTED_HASH:
        raise SystemExit(f"adapter hash mismatch: {found}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate with multitask DPO pass 2.")
    parser.add_argument("--medium", choices=tuple(INSTRUCTIONS), default="blog")
    parser.add_argument("--title", required=True, help="Topic or title placed in the user instruction.")
    parser.add_argument("--instruction", default=None, help="Replace the medium instruction. One user turn.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override the medium ceiling.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_adapter()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the 4-bit loader.")
    if args.seed is not None:
        set_seed(args.seed)

    instruction = args.instruction or INSTRUCTIONS[args.medium].format(title=args.title)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # The scored drafts tokenized this rendered string with the tokenizer
    # default, which adds a second beginning-of-sequence token. Keep that path.
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    prompt_tokens = int(encoded["input_ids"].shape[1])
    ceiling = args.max_new_tokens if args.max_new_tokens is not None else CEILINGS[args.medium]
    new_tokens = min(ceiling, TOTAL - prompt_tokens)
    if new_tokens < 32:
        raise SystemExit(f"prompt is {prompt_tokens} tokens and leaves no room inside {TOTAL}")

    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        revision=REVISION,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=PAD_ID,
            eos_token_id=EOS_IDS,
        )
    new_ids = output[0, prompt_tokens:].tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    stopped = "eos" if new_ids and new_ids[-1] in set(EOS_IDS) else "length"
    print(text)
    print(
        f"\n[{args.medium}] prompt_tokens={prompt_tokens} new_tokens={len(new_ids)} "
        f"ceiling={new_tokens} stop={stopped}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
