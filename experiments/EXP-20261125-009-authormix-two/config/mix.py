"""Two-author signed layer-wise mixing. The mixture applies summed low-rank updates, not averaged factors."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PegasusForConditionalGeneration, PegasusTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
TEXT_DIR = Path(r"D:\hf-models\authormix\texts")
OUT = Path(r"D:\hf-models\authormix\EXP-20261125-009")
PEGASUS_ID = "tuner007/pegasus_paraphrase"
PEGASUS_REVISION = "0159e2949ca73657a2f1329898f51b7bb53b9ab2"
BOOKS = {"twain": TEXT_DIR / "twain_76.txt", "austen": TEXT_DIR / "austen_1342.txt"}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")
WORD_RE = re.compile(r"[a-z']+")
STEPS = 12
MIX_STEPS = 20
RANK = 8
ALPHA = 16
SCALE = ALPHA / RANK


def quant_model():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )


def body(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore")
    start = text.upper().find("*** START OF")
    end = text.upper().find("*** END OF")
    if start >= 0 and end > start:
        text = text[start:end]
    return text


def sentences(path: Path, count: int) -> list[str]:
    found = []
    for match in SENTENCE_RE.finditer(body(path)):
        sentence = " ".join(match.group().split())
        if 8 <= len(sentence.split()) <= 30 and "gutenberg" not in sentence.lower():
            found.append(sentence)
        if len(found) == count:
            break
    if len(found) < count:
        raise SystemExit(f"too few sentences in {path}")
    return found


def usable(target: str, paraphrase: str, seen: set[str]) -> bool:
    if len(paraphrase.split()) < 4 or paraphrase.lower() in seen or paraphrase == target:
        return False
    source = {token for token in WORD_RE.findall(target.lower()) if len(token) > 3}
    para = set(WORD_RE.findall(paraphrase.lower()))
    return not source or bool(source & para)


def paraphrase(books: dict[str, list[str]]) -> list[dict]:
    tokenizer = PegasusTokenizer.from_pretrained(PEGASUS_ID, revision=PEGASUS_REVISION, local_files_only=True)
    model = PegasusForConditionalGeneration.from_pretrained(PEGASUS_ID, revision=PEGASUS_REVISION, local_files_only=True).to("cuda").eval()
    rows, seen = [], set()
    for author, items in books.items():
        for index, sentence in enumerate(items):
            torch.manual_seed(298 + index)
            encoded = {key: value.to(model.device) for key, value in tokenizer(sentence, truncation=True, max_length=60, return_tensors="pt").items()}
            with torch.inference_mode():
                generated = model.generate(**encoded, num_beams=4, max_new_tokens=60)
            text = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            if not usable(sentence, text, seen):
                continue
            seen.add(text.lower())
            rows.append({"author": author, "target": sentence, "paraphrase": text})
    del model
    torch.cuda.empty_cache()
    return rows


def train_adapter(rows: list[dict], tokenizer, name: str) -> None:
    model = get_peft_model(quant_model(), LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none", target_modules=TARGETS, task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=2e-4)
    last = None
    for step in range(STEPS):
        row = rows[step % len(rows)]
        prompt_ids = tokenizer(row["paraphrase"], add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        ids = torch.tensor([prompt_ids + answer_ids[:256 - len(prompt_ids)]], device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt_ids)] = -100
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        last = float(loss.detach())
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    print(name, "loss", round(last, 4), flush=True)
    del model
    torch.cuda.empty_cache()


def layer_of(name: str) -> int:
    return int(name.split("layers.")[1].split(".")[0])


def load_factors(path: Path) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
    state = load_file(path / "adapter_model.safetensors")
    factors = {}
    for key, value in state.items():
        if "lora_A" not in key:
            continue
        module = next(name for name in TARGETS if f".{name}." in key)
        factors[(layer_of(key), module)] = (value.float().cuda(), state[key.replace("lora_A", "lora_B")].float().cuda())
    return factors


def main() -> None:
    books = {name: sentences(path, 8) for name, path in BOOKS.items()}
    rows = paraphrase(books)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "source_pairs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    lemkin = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    for author in BOOKS:
        train_adapter([row for row in rows if row["author"] == author], tokenizer, author)
    train_adapter(lemkin[:8], tokenizer, "lemkin_direct")
    factors = [load_factors(OUT / author) for author in BOOKS]
    model = quant_model().eval()
    modules = {}
    for name, module in model.named_modules():
        if any(name.endswith(target) for target in TARGETS) and "layers." in name:
            modules[(layer_of(name), name.rsplit(".", 1)[-1])] = module
    layers = sorted({key[0] for key in modules})
    mixing = torch.nn.Parameter(torch.full((2, len(layers)), 0.5, device="cuda"))
    index_of = {layer: index for index, layer in enumerate(layers)}
    layer_energy = {}

    def make_hook(key):
        def hook(module, inputs, output):
            hidden = inputs[0]
            extra = torch.zeros_like(output)
            for author_index, factor in enumerate(factors):
                matrix_a, matrix_b = factor[key]
                weight = mixing[author_index, index_of[key[0]]]
                extra = extra + weight * SCALE * (hidden.float() @ matrix_a.T @ matrix_b.T).to(output.dtype)
            layer_energy[key] = float(extra.detach().abs().mean())
            return output + extra
        return hook

    hooks = [module.register_forward_hook(make_hook(key)) for key, module in modules.items()]
    probe = tokenizer("A short probe of the mixture.", return_tensors="pt").to(model.device)
    with torch.inference_mode():
        mixing.data.zero_()
        base_logits = model(**probe).logits.detach()
        mixing.data[0, 0] = 1
        layer_energy.clear()
        model(**probe)
        layer0 = layer_energy[(0, "q_proj")]
        layer5 = layer_energy[(5, "q_proj")]
        mixing.data.zero_()
        mixing.data[0, :] = 1
        twain_logits = model(**probe).logits.detach()
        mixing.data.zero_()
        mixing.data[1, :] = 1
        austen_logits = model(**probe).logits.detach()
        mixing.data[:] = torch.tensor([1.0, -1.0], device="cuda").unsqueeze(1)
        signed_logits = model(**probe).logits.detach()
    checks = {
        "twain_changes_base": float((twain_logits - base_logits).abs().max()) > 0,
        "austen_changes_base": float((austen_logits - base_logits).abs().max()) > 0,
        "layer0_active_when_selected": layer0 > 0,
        "layer5_silent_when_unselected": layer5 == 0,
        "negative_changes_twain": float((signed_logits - twain_logits).abs().max()) > 0,
    }
    print(json.dumps(checks), flush=True)
    if not all(checks.values()):
        raise SystemExit("mixing checks failed")
    mixing.data.fill_(0.5)
    start = mixing.detach().clone()
    optimizer = torch.optim.AdamW([mixing], lr=1e-2)
    train_rows = lemkin[:8]
    for step in range(MIX_STEPS):
        row = train_rows[step % len(train_rows)]
        prompt_ids = tokenizer(row["paraphrase"], add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        ids = torch.tensor([prompt_ids + answer_ids[:128]], device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt_ids)] = -100
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        grad = float(mixing.grad.detach().abs().sum()) if mixing.grad is not None else 0.0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == 0:
            checks["mix_grad"] = grad
        if step == MIX_STEPS - 1:
            print("mix", round(float(loss.detach()), 4), "grad0", grad, flush=True)
    learned = mixing.detach().float().cpu().clone()
    checks["coefficients_changed"] = float((learned.cuda() - start).abs().sum()) > 0
    checks["negative_coefficients"] = int((learned < 0).sum())
    path = EXP / "metrics" / "mixing.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mixing": learned}, path)
    mixing.data.copy_(torch.load(path, weights_only=True)["mixing"].to(mixing.device))
    with torch.inference_mode():
        reloaded = model(**probe).logits.detach()
        mixing.data.copy_(learned.to(mixing.device))
        original = model(**probe).logits.detach()
    checks["reload_max_abs"] = float((reloaded - original).abs().max())
    eval_rows = lemkin[8:12]
    generations = []
    schedules = {
        "base": torch.zeros_like(learned),
        "twain": torch.tensor([1.0, 0.0]).unsqueeze(1).expand_as(learned).contiguous(),
        "austen": torch.tensor([0.0, 1.0]).unsqueeze(1).expand_as(learned).contiguous(),
        "uniform": torch.full_like(learned, 0.5),
        "learned": learned,
    }
    for name, weights in schedules.items():
        mixing.data.copy_(weights.to(mixing.device))
        for row in eval_rows:
            encoded = tokenizer(row["paraphrase"], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(**encoded, do_sample=False, max_new_tokens=40)
            text = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            generations.append({"arm": name, "id": row["id"], "output": text})
    for hook in hooks:
        hook.remove()
    del model
    torch.cuda.empty_cache()
    direct = PeftModel.from_pretrained(quant_model(), OUT / "lemkin_direct")
    direct.eval()
    for row in eval_rows:
        encoded = tokenizer(row["paraphrase"], return_tensors="pt").to(direct.device)
        with torch.inference_mode():
            generated = direct.generate(**encoded, do_sample=False, max_new_tokens=40)
        text = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        generations.append({"arm": "lemkin_direct", "id": row["id"], "output": text})
    (EXP / "raw" / "generations.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in generations), encoding="utf-8")
    (EXP / "metrics" / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
