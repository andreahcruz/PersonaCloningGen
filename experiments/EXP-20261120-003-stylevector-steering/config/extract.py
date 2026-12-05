"""Last-token mean-difference style vectors. Equation 7 of the local StyleVector paper."""
from __future__ import annotations

import json
import sys

import torch

from common import CHECKPOINT, EXPECTED_250, EXP, LAYERS, PINNED, llama_layers


def sha256_file(path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hidden_of(output):
    if isinstance(output, tuple):
        return output[0]
    return output


def last_token(model, tokenizer, text: str, layers: tuple[int, ...]) -> dict[int, torch.Tensor]:
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make(layer: int):
        def hook(_module, _inputs, output):
            hidden = hidden_of(output)
            captured[layer] = hidden[0, -1].detach().float().cpu()
        return hook

    stack = llama_layers(model)
    for layer in layers:
        handles.append(stack[layer].register_forward_hook(make(layer)))
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=True).to(model.device)
    with torch.inference_mode():
        model(**encoded, use_cache=False)
    for handle in handles:
        handle.remove()
    if set(captured) != set(layers):
        raise RuntimeError(f"hooks missed layers {set(layers) - set(captured)}")
    return captured


def main() -> None:
    which = sys.argv[1]
    if which not in {"base", "checkpoint250"}:
        raise SystemExit("usage: extract.py base|checkpoint250")
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_250:
        raise SystemExit("checkpoint 250 hash changed")
    pairs = [json.loads(line) for line in (EXP / "raw" / "retained_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    from unsloth import FastLanguageModel

    path = PINNED if which == "base" else CHECKPOINT
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(path),
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    sums = {layer: None for layer in LAYERS}
    mags = {layer: [] for layer in LAYERS}
    for pair in pairs:
        positive = last_token(model, tokenizer, pair["x"] + "\n\n" + pair["authentic"], LAYERS)
        negative = last_token(model, tokenizer, pair["x"] + "\n\n" + pair["neutral"], LAYERS)
        for layer in LAYERS:
            delta = positive[layer] - negative[layer]
            sums[layer] = delta if sums[layer] is None else sums[layer] + delta
            mags[layer].append(float(positive[layer].abs().mean()))
    out_dir = EXP / "metrics" / "directions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for layer, total in sums.items():
        vector = total / len(pairs)
        payload = {
            "model": which,
            "layer": layer,
            "pairs": len(pairs),
            "extractor": "mean_difference",
            "normalized": False,
            "norm": float(torch.linalg.vector_norm(vector)),
            "dimension": int(vector.numel()),
            "source_ids": [pair["id"] for pair in pairs],
            "vector": [round(float(value), 6) for value in vector.tolist()],
        }
        (out_dir / f"{which}_layer{layer}.json").write_text(json.dumps(payload), encoding="utf-8")
        print(which, layer, "norm", round(payload["norm"], 3), "dim", payload["dimension"], "pos_abs_mean", round(sum(mags[layer]) / len(mags[layer]), 4), "vec_abs_mean", round(float(vector.abs().mean()), 4))


if __name__ == "__main__":
    main()
