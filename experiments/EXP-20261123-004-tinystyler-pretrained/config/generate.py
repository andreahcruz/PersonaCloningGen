"""Run the authors' pretrained TinyStyler weights without importing their module.

The class matches the reviewed tinystyler.py generate path. Weights load with weights_only=True.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, T5ForConditionalGeneration, set_seed

EXP = Path(__file__).resolve().parents[1]
REVISION = "2a879107b2ec342e57170b82cdc344d5179fa32b"
T5_ID = "google/t5-v1_1-large"
T5_REVISION = "a98b0fcd0b8137ded40cdf0c0cf0ee884e7c9726"
STYLE_ID = "AnnaWegmann/Style-Embedding"
STYLE_REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"
FILES = {
    "tinystyler": Path.home() / ".cache/huggingface/hub/models--tinystyler--tinystyler/snapshots/2a879107b2ec342e57170b82cdc344d5179fa32b/tinystyler_model_weights.pt",
    "tinystyler_sim": Path(r"D:\hf-models\tinystyler\tinystyler_sim_model_weights.pt"),
}


class TinyStyler(torch.nn.Module):
    def __init__(self, base_model: str, ctrl_embed_dim: int = 768):
        super().__init__()
        self.model = T5ForConditionalGeneration.from_pretrained(
            base_model, revision=T5_REVISION, local_files_only=True,
        )
        self.proj = torch.nn.Linear(ctrl_embed_dim, self.model.config.d_model)

    def generate(self, input_ids, attention_mask, style, **kwargs):
        style_embed = self.proj(style.unsqueeze(1))
        input_embeds = self.model.get_input_embeddings()(input_ids)
        input_embeds = torch.cat([style_embed, input_embeds], dim=1)
        attention_mask = torch.cat(
            [torch.ones((input_embeds.shape[0], 1), device=attention_mask.device), attention_mask],
            dim=1,
        )
        return self.model.generate(inputs_embeds=input_embeds, attention_mask=attention_mask, **kwargs)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_style(model, tokenizer, texts: list[str], device: str) -> torch.Tensor:
    vectors = []
    for text in texts:
        encoded = tokenizer(text, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vectors.append((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1))
    return torch.cat(vectors, dim=0).mean(dim=0)


def load_weights(model: TinyStyler, path: Path, device: str) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise SystemExit(f"unexpected checkpoint type: {type(state)}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return {
        "keys": len(state),
        "missing": len(missing),
        "unexpected": len(unexpected),
        "proj_shape": list(model.proj.weight.shape),
        "d_model": int(model.model.config.d_model),
    }


def main() -> None:
    device = "cuda"
    examples = json.loads((EXP / "metrics" / "style_examples.json").read_text(encoding="utf-8"))
    frozen = json.loads((EXP / "metrics" / "frozen_inputs.json").read_text(encoding="utf-8"))
    style_tokenizer = AutoTokenizer.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True)
    style_model = AutoModel.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True).to(device).eval()
    style = mean_style(style_model, style_tokenizer, [row["text"] for row in examples["examples"]], device)
    del style_model
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(T5_ID, revision=T5_REVISION, legacy=True, local_files_only=True)
    reports = {}
    generations = []
    for name, path in FILES.items():
        path = FILES[name]
        if not path.is_file():
            raise SystemExit(f"missing weights: {path}")
        model = TinyStyler(T5_ID)
        report = load_weights(model, path, device)
        report["sha256"] = sha256(path)
        report["bytes"] = path.stat().st_size
        encoded = tokenizer([frozen["inputs"][0]["text"]], padding="longest", truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            base_embeds = model.model.get_input_embeddings()(encoded["input_ids"])
            styled = model.proj(style.to(device).unsqueeze(0).unsqueeze(1))
            zero = model.proj(torch.zeros_like(style).to(device).unsqueeze(0).unsqueeze(1))
        report["style_projection_max_abs"] = float(styled.abs().max())
        report["zero_style_diff_max_abs"] = float((styled - zero).abs().max())
        set_seed(42)
        first = model.generate(**encoded, style=style.to(device).unsqueeze(0), do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=16)
        set_seed(42)
        second = model.generate(**encoded, style=style.to(device).unsqueeze(0), do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=16)
        report["repeat_identical"] = bool(torch.equal(first, second))
        reports[name] = report
        for row in frozen["inputs"]:
            batch = tokenizer([row["text"]], padding="longest", truncation=True, return_tensors="pt").to(device)
            set_seed(42)
            with torch.inference_mode():
                output = model.generate(
                    **batch, style=style.to(device).unsqueeze(0),
                    do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=128,
                )
            text = tokenizer.decode(output[0], skip_special_tokens=True).strip()
            generations.append({"arm": name, "input_id": row["id"], "source": row["text"], "output": text})
            print(name, row["id"], len(text.split()), flush=True)
        del model
        torch.cuda.empty_cache()
    (EXP / "metrics" / "load_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    raw = EXP / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "generations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in generations), encoding="utf-8",
    )
    if any(item["proj_shape"] != [1024, 768] or item["d_model"] != 1024 for item in reports.values()):
        raise SystemExit(reports)
    if any(item["zero_style_diff_max_abs"] == 0 or not item["repeat_identical"] for item in reports.values()):
        raise SystemExit(reports)


if __name__ == "__main__":
    main()
