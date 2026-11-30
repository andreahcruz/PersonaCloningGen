"""Generate posts for the Musk evaluation prompts with one model, the same way for every model (Colab GPU).

Same chat template (the base model's), same sampling, one seed per prompt, so base, SFT and DPO outputs are
comparable. The prompt is used exactly as written in the prompt file; the model never sees the reference tweet.

    python generate_eval_outputs.py --prompts eval_prompts_val.jsonl --out out_base.jsonl
    python generate_eval_outputs.py --prompts eval_prompts_val.jsonl --adapter /path/to/dpo_adapter --out out_dpo.jsonl
Then on the laptop: musk_eval.py --model base=out_base.jsonl --model dpo=out_dpo.jsonl --compare base dpo ...
"""
import argparse
import json
import pathlib
import time

BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
DECODING = {"max_new_tokens": 120, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.0}
SEED = 260


def load(model_id, revision, adapter, four_bit=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    kw = {}
    if four_bit and torch.cuda.is_available():
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=compute), "device_map": "auto"}
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **kw).eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
    return model, tok


def generate(model, tok, prompt, seed):
    import torch
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    enc.pop("token_type_ids", None)             # some tokenizer classes add it; Llama does not use it
    stops = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")} if isinstance(i, int) and i >= 0]
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, eos_token_id=stops, pad_token_id=tok.eos_token_id, **DECODING)
    new = out[0][enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip(), int(len(new))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA/QLoRA adapter folder (SFT or DPO); omit for the base model")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION)
    ap.add_argument("--name", default=None, help="label stored with each output")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()][: a.limit]
    out = pathlib.Path(a.out)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    model, tok = load(a.model, a.revision, a.adapter, four_bit=not a.no_4bit)
    name = a.name or (pathlib.Path(a.adapter).name if a.adapter else "base")
    with open(out, "a", encoding="utf-8") as h:
        for i, p in enumerate(prompts):
            if p["id"] in done:
                continue                       # resumes after a disconnect
            t0 = time.time()
            text, n_new = generate(model, tok, p["prompt"], SEED + i)
            h.write(json.dumps({"id": p["id"], "split": p.get("split"), "model": name, "adapter": a.adapter, "output": text,
                                "new_tokens": n_new, "seconds": round(time.time() - t0, 2), "decoding": DECODING,
                                "seed": SEED + i}, ensure_ascii=False) + "\n")
            h.flush()
            print(f"[{i + 1}/{len(prompts)}] {text[:90]!r}", flush=True)


if __name__ == "__main__":
    main()
