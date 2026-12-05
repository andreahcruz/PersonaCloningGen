"""Popp contrastive steering, predicted steering, and predicted LoRA.

Manual steering is the residual difference between an author passage and a
content-matched paraphrase, at one layer. The paper uses the model's own
neutral abstract and layers chosen on validation. Predicted steering and the
hypernetwork are trained with teacher-forced token loss. The frozen encoder is
Wegmann STYLE because STAR is not local. The hypernetwork predicts rank-4
q_proj and v_proj at one layer. A direct LoRA uses the same rank and steps.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
TWAIN = Path(r"D:\hf-models\authormix\texts\twain_76.txt")
STYLE = Path.home() / ".cache/huggingface/hub/models--AnnaWegmann--Style-Embedding/snapshots/d7d0f5ca829316a8f5695e49dfce80b86db5e76c"
OUT = Path(r"D:\hf-models\literature\EXP-20261125-015")
LAYER = 16
RANK = 4


def quant():
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)


def content_overlap(left: str, right: str) -> float:
    stop = {"that", "this", "with", "from", "have", "were", "been", "just"}
    left_set = {word for word in left.lower().split() if len(word) > 3 and word not in stop}
    right_set = {word for word in right.lower().split() if len(word) > 3 and word not in stop}
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def load_base():
    model = AutoModelForCausalLM.from_pretrained(PINNED, local_files_only=True, device_map="cuda", quantization_config=quant())
    model.eval()
    return model


def layer_module(model):
    return model.model.layers[LAYER]


def mean_residual(model, tokenizer, text: str) -> torch.Tensor:
    captured = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["value"] = hidden.detach().float().mean(dim=1)[0].cpu()

    handle = layer_module(model).register_forward_hook(hook)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=96).to(model.device)
    with torch.inference_mode():
        model(**encoded)
    handle.remove()
    return captured["value"]


def author_vector(tokenizer, texts: list[str]) -> torch.Tensor:
    encoder_tokenizer = AutoTokenizer.from_pretrained(STYLE, local_files_only=True)
    encoder = AutoModel.from_pretrained(STYLE, local_files_only=True).to("cpu").eval()
    vectors = []
    for text in texts:
        encoded = encoder_tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.inference_mode():
            hidden = encoder(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        vectors.append(pooled[0].float())
    del encoder
    return torch.stack(vectors).mean(dim=0)


class SteeringNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 4096))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, author: torch.Tensor) -> torch.Tensor:
        return self.net(author)


class LoRANet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(768, 64), nn.Tanh())
        self.shapes = {"q_a": (RANK, 4096), "q_b": (4096, RANK), "v_a": (RANK, 4096), "v_b": (1024, RANK)}
        self.heads = nn.ModuleDict({name: nn.Linear(64, shape[0] * shape[1]) for name, shape in self.shapes.items()})
        for name, head in self.heads.items():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            if name.endswith("_a"):
                nn.init.uniform_(head.bias, -0.01, 0.01)

    def factors(self, author: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.backbone(author)
        return {name: head(hidden).view(self.shapes[name]) for name, head in self.heads.items()}


def nll(model, tokenizer, text: str) -> torch.Tensor:
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=96).input_ids.to(model.device)
    logits = model(input_ids=ids).logits[:, :-1, :]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1))


def main() -> None:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [row for row in rows if content_overlap(row["target"], row["paraphrase"]) > 0][:4]
    if len(kept) < 4:
        raise SystemExit("not enough content-matched pairs")
    overlaps = [round(content_overlap(row["target"], row["paraphrase"]), 3) for row in kept]
    twain = " ".join(TWAIN.read_text(encoding="utf-8", errors="replace").split())
    twain_bits = [twain[index:index + 240] for index in (8000, 12000, 16000, 20000)]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = load_base()
    author = torch.stack([mean_residual(model, tokenizer, row["target"]) for row in kept])
    matched = torch.stack([mean_residual(model, tokenizer, row["paraphrase"]) for row in kept])
    unmatched = torch.stack([mean_residual(model, tokenizer, text) for text in twain_bits])
    manual = author.mean(0) - matched.mean(0)
    other = author.mean(0) - unmatched.mean(0)
    random = torch.randn_like(manual)
    random = random / random.norm() * manual.norm()
    state = {"vector": torch.zeros_like(manual)}

    def steer(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden + state["vector"].to(device=hidden.device, dtype=hidden.dtype)
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    handle = layer_module(model).register_forward_hook(steer)
    probe = tokenizer(kept[0]["target"], return_tensors="pt", truncation=True, max_length=32).to(model.device)
    with torch.inference_mode():
        base_logits = model(**probe).logits
        state["vector"] = manual
        steered_logits = model(**probe).logits
    logit_delta = float((base_logits - steered_logits).abs().max())
    state["vector"] = torch.zeros_like(manual)
    za = author_vector(tokenizer, [row["target"] for row in kept]).to(model.device)
    predictor = SteeringNet().to(model.device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=1e-3)
    steer_grad = 0.0
    for step in range(6):
        state["vector"] = predictor(za)
        loss = nll(model, tokenizer, kept[step % 4]["target"])
        optimizer.zero_grad()
        loss.backward()
        steer_grad = float(torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0))
        optimizer.step()
        print("steer", step, round(float(loss.detach()), 4), round(steer_grad, 4), flush=True)
    predicted = predictor(za).detach()
    handle.remove()
    factors_state = {}

    def lora_hook(module, inputs, output):
        name = "q" if "q_proj" in module.__class__.__name__ or getattr(module, "weight_name", "") == "q" else None
        return output

    # Attach by module identity after looking up the projections.
    projections = {
        "q": layer_module(model).self_attn.q_proj,
        "v": layer_module(model).self_attn.v_proj,
    }
    hyper = LoRANet().to(model.device)

    def make_hook(which: str):
        def hook(module, inputs, output):
            if which + "_a" not in factors_state:
                return output
            hidden = inputs[0]
            matrix_a = factors_state[which + "_a"]
            matrix_b = factors_state[which + "_b"]
            update = hidden.float() @ matrix_a.transpose(0, 1) @ matrix_b.transpose(0, 1)
            return output + update.to(output.dtype)
        return hook

    handles = [module.register_forward_hook(make_hook(name)) for name, module in projections.items()]
    optimizer = torch.optim.AdamW(hyper.parameters(), lr=1e-4)
    lora_grad = 0.0
    for step in range(6):
        factors_state.clear()
        factors_state.update(hyper.factors(za))
        loss = nll(model, tokenizer, kept[step % 4]["target"])
        optimizer.zero_grad()
        loss.backward()
        lora_grad = float(torch.nn.utils.clip_grad_norm_(hyper.parameters(), 1.0))
        optimizer.step()
        print("lora", step, round(float(loss.detach()), 4), round(lora_grad, 4), flush=True)
    saved_factors = {key: value.detach().cpu() for key, value in hyper.factors(za).items()}
    for item in handles:
        item.remove()
    update_norm = float(sum(value.abs().sum() for value in saved_factors.values()))
    del model
    torch.cuda.empty_cache()
    direct = load_base()
    direct = get_peft_model(direct, LoraConfig(r=RANK, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    direct.train()
    watched = next(parameter for parameter in direct.parameters() if parameter.requires_grad)
    before = watched.detach().float().cpu().clone()
    optimizer = torch.optim.AdamW((parameter for parameter in direct.parameters() if parameter.requires_grad), lr=2e-4)
    for step in range(6):
        loss = nll(direct, tokenizer, kept[step % 4]["target"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    direct_delta = float((watched.detach().float().cpu() - before).abs().sum())
    OUT.mkdir(parents=True, exist_ok=True)
    direct.save_pretrained(OUT / "direct_lora")
    torch.save({"manual": manual, "unmatched": other, "random": random, "predicted": predicted.cpu(), "factors": saved_factors}, OUT / "directions.pt")
    report = {
        "content_overlap": overlaps,
        "manual_norm": float(manual.norm()),
        "predicted_norm": float(predicted.float().cpu().norm()),
        "cosine_manual_predicted": float(F.cosine_similarity(manual, predicted.float().cpu(), dim=0)),
        "logit_delta_manual": logit_delta,
        "steer_grad": steer_grad,
        "lora_grad": lora_grad,
        "predicted_lora_abs_sum": update_norm,
        "direct_lora_delta": direct_delta,
        "encoder": "AnnaWegmann/Style-Embedding; STAR is not local",
        "scope": "layer 16 only; paper selects a layer subset on validation and uses q_proj and v_proj",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if logit_delta == 0 or steer_grad == 0 or lora_grad == 0 or update_norm == 0 or direct_delta == 0:
        raise SystemExit("a Popp mechanism did not affect the model")


if __name__ == "__main__":
    main()
