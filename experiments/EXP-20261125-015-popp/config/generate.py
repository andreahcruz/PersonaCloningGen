"""Short cached generations for the saved Popp directions. Not a full-article score."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
STORE = Path(r"D:\hf-models\literature\EXP-20261125-015")
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance  # noqa: E402

LAYER = 16


def main() -> None:
    saved = torch.load(STORE / "directions.pt", map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    state = {"vector": None, "factors": None}

    def steer(_module, _inputs, output):
        if state["vector"] is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden + state["vector"].to(device=hidden.device, dtype=hidden.dtype)
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    def make_hook(which: str):
        def hook(_module, inputs, output):
            if not state["factors"] or which + "_a" not in state["factors"]:
                return output
            update = inputs[0].float() @ state["factors"][which + "_a"].transpose(0, 1) @ state["factors"][which + "_b"].transpose(0, 1)
            return output + update.to(output.dtype)
        return hook

    layer = model.model.layers[LAYER]
    handles = [layer.register_forward_hook(steer)]
    handles.append(layer.self_attn.q_proj.register_forward_hook(make_hook("q")))
    handles.append(layer.self_attn.v_proj.register_forward_hook(make_hook("v")))
    title = "Can a startup hire its first VP too early?"
    instruction = f"Write two sentences in the style of Jason Lemkin about: {title}"
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
    arms = {
        "zero": {"vector": torch.zeros_like(saved["manual"]), "factors": None},
        "matched": {"vector": saved["manual"], "factors": None},
        "unmatched": {"vector": saved["unmatched"], "factors": None},
        "random": {"vector": saved["random"], "factors": None},
        "predicted_steer": {"vector": saved["predicted"], "factors": None},
        "predicted_lora": {"vector": None, "factors": saved["factors"]},
    }
    outputs = {}
    for name, setting in arms.items():
        state["vector"] = None if setting["vector"] is None else setting["vector"].to(model.device)
        state["factors"] = None if setting["factors"] is None else {key: value.to(model.device) for key, value in setting["factors"].items()}
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        outputs[name] = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(name, outputs[name][:80], flush=True)
    for handle in handles:
        handle.remove()
    direct = PeftModel.from_pretrained(model, STORE / "direct_lora")
    encoded = tokenizer(prompt, return_tensors="pt").to(direct.device)
    with torch.inference_mode():
        output = direct.generate(**encoded, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    outputs["direct_lora"] = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    style = reference_profile(load_reference_texts(40)["blog"], STYLE_FEATURE_NAMES)
    scores = {name: round(style_distance(text, style), 3) for name, text in outputs.items()}
    report = {"title": title, "outputs": outputs, "style": scores, "distinct_outputs": len(set(outputs.values())), "budget": "48 greedy tokens; not comparable to full articles"}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "generations.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()
