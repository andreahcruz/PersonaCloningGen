"""Two-author signed layer-wise mixing. Not the ten-author AuthorMix reproduction."""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PegasusForConditionalGeneration, PegasusTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
TEXT_DIR = Path(r"D:\hf-models\authormix\texts")
OUT = Path(r"D:\hf-models\authormix\EXP-20261125-007")
PEGASUS_ID = "tuner007/pegasus_paraphrase"
PEGASUS_REVISION = "0159e2949ca73657a2f1329898f51b7bb53b9ab2"
SOURCES = {
    "twain": "https://www.gutenberg.org/cache/epub/76/pg76.txt",
    "austen": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
}
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")
STEPS = 12
MIX_STEPS = 20
RANK = 8
ALPHA = 16


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quant_model():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )


def sentences_from(path: Path, count: int) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    marker = text.lower().find("*** start of")
    if marker >= 0:
        text = text[marker:]
    found = []
    for match in SENTENCE_RE.finditer(text):
        sentence = " ".join(match.group().split())
        words = sentence.split()
        if 8 <= len(words) <= 30 and "gutenberg" not in sentence.lower():
            found.append(sentence)
        if len(found) == count:
            break
    return found


def download() -> dict[str, list[str]]:
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    texts = {}
    for name, url in SOURCES.items():
        path = TEXT_DIR / f"{name}.txt"
        if not path.exists() or path.stat().st_size < 1000:
            request = urllib.request.Request(url, headers={"User-Agent": "DATA298B-research/1.0 (educational; local style study)"})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        texts[name] = sentences_from(path, 8)
        if len(texts[name]) < 8:
            raise SystemExit(f"too few sentences for {name}")
    return texts


def paraphrase(texts: dict[str, list[str]]) -> list[dict]:
    tokenizer = PegasusTokenizer.from_pretrained(PEGASUS_ID, revision=PEGASUS_REVISION, local_files_only=True)
    model = PegasusForConditionalGeneration.from_pretrained(PEGASUS_ID, revision=PEGASUS_REVISION, local_files_only=True).to("cuda").eval()
    rows = []
    for author, sentences in texts.items():
        for index, sentence in enumerate(sentences):
            torch.manual_seed(298 + index)
            encoded = tokenizer(sentence, truncation=True, max_length=60, return_tensors="pt")
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(**encoded, num_beams=4, max_new_tokens=60)
            rows.append({
                "author": author,
                "target": sentence,
                "paraphrase": tokenizer.decode(generated[0], skip_special_tokens=True).strip(),
            })
    del model
    torch.cuda.empty_cache()
    return rows


def train_adapter(rows: list[dict], tokenizer, name: str) -> str:
    model = quant_model()
    model = get_peft_model(model, LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=2e-4)
    for step in range(STEPS):
        row = rows[step % len(rows)]
        prompt_ids = tokenizer(row["paraphrase"], add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        answer_ids = answer_ids[:512 - len(prompt_ids)]
        ids = torch.tensor([prompt_ids + answer_ids], device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt_ids)] = -100
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == STEPS - 1:
            print(name, "loss", round(float(loss.detach()), 4), flush=True)
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    digest = sha256(path / "adapter_model.safetensors")
    del model
    torch.cuda.empty_cache()
    return digest


def layer_of(name: str) -> int:
    return int(name.split("layers.")[1].split(".")[0])


def load_factors(path: Path) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
    state = load_file(path / "adapter_model.safetensors")
    factors = {}
    for key, value in state.items():
        if "lora_A" not in key:
            continue
        module = "q_proj" if ".q_proj." in key else "v_proj"
        factors[(layer_of(key), module)] = (value.float().cuda(), state[key.replace("lora_A", "lora_B")].float().cuda())
    return factors


def main() -> None:
    texts = download()
    pairs = paraphrase(texts)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "source_pairs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    hashes = {}
    for author in SOURCES:
        hashes[author] = train_adapter([row for row in pairs if row["author"] == author], tokenizer, author)
        print(author, hashes[author], flush=True)
    factors = [load_factors(OUT / author) for author in SOURCES]
    model = quant_model()
    model.eval()
    model.config.use_cache = False
    modules = {}
    for name, module in model.named_modules():
        if name.endswith("q_proj") or name.endswith("v_proj"):
            modules[(layer_of(name), "q_proj" if name.endswith("q_proj") else "v_proj")] = module
    layers = sorted({key[0] for key in modules})
    mixing = torch.nn.Parameter(torch.full((2, len(layers)), 0.5, device="cuda"))
    layer_index = {layer: index for index, layer in enumerate(layers)}
    scale = ALPHA / RANK
    hooks = []

    def make_hook(key):
        def hook(module, inputs, output):
            hidden = inputs[0]
            extra = torch.zeros_like(output)
            for author_index, factor in enumerate(factors):
                matrix_a, matrix_b = factor[key]
                weight = mixing[author_index, layer_index[key[0]]]
                extra = extra + weight * scale * (hidden.float() @ matrix_a.T @ matrix_b.T).to(output.dtype)
            return output + extra
        return hook

    for key, module in modules.items():
        hooks.append(module.register_forward_hook(make_hook(key)))
    probe = tokenizer("A short probe.", return_tensors="pt").to(model.device)
    with torch.inference_mode():
        mixing.data[:] = torch.tensor([[1.0, 0.0]], device="cuda").T.expand_as(mixing)
        first = model(**probe).logits
        mixing.data[:] = torch.tensor([[1.0, -1.0]], device="cuda").T.expand_as(mixing)
        second = model(**probe).logits
    negative_changes_logits = float((first - second).abs().max()) > 0
    print("negative_coefficient_changes_logits", negative_changes_logits, flush=True)
    if not negative_changes_logits:
        raise SystemExit("signed mixing did not change the forward pass")
    lemkin = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows, eval_rows = lemkin[:8], lemkin[8:12]
    mixing.data.fill_(0.5)
    optimizer = torch.optim.AdamW([mixing], lr=1e-2)
    for step in range(MIX_STEPS):
        row = train_rows[step % len(train_rows)]
        prompt_ids = tokenizer(row["paraphrase"], add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        ids = torch.tensor([prompt_ids + answer_ids[:128]], device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt_ids)] = -100
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == MIX_STEPS - 1:
            print("mix", round(float(loss.detach()), 4), "min", round(float(mixing.min()), 4), flush=True)
    learned = mixing.detach().float().cpu().clone()
    controls = {
        "twain": torch.tensor([1.0, 0.0]),
        "austen": torch.tensor([0.0, 1.0]),
        "uniform": torch.tensor([0.5, 0.5]),
        "learned": learned,
    }
    generations = []
    for name, weights in controls.items():
        applied = weights.to(mixing.device)
        if applied.ndim == 1:
            mixing.data[:] = applied.unsqueeze(1).expand_as(mixing)
        else:
            mixing.data.copy_(applied)
        for row in eval_rows:
            encoded = tokenizer(row["paraphrase"], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(**encoded, do_sample=False, max_new_tokens=40)
            text = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            generations.append({"arm": name, "id": row["id"], "output": text})
            print(name, row["id"], len(text.split()), flush=True)
    for hook in hooks:
        hook.remove()
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    torch.save({"mixing": learned, "negative_coefficient_changes_logits": negative_changes_logits}, EXP / "metrics" / "mixing.pt")
    (EXP / "raw" / "generations.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in generations), encoding="utf-8")
    report = {
        "authors": hashes,
        "negative_coefficient_changes_logits": negative_changes_logits,
        "mixing_min": round(float(learned.min()), 4),
        "mixing_max": round(float(learned.max()), 4),
        "negative_layers": int((learned < 0).sum()),
        "adaptation": "two public-domain authors, q_proj and v_proj only, mixing trained by token loss rather than the paper reward",
    }
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
