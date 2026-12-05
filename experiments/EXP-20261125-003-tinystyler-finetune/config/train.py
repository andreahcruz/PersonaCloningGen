"""Author-specific fine-tune of the published TinyStyler checkpoint."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, T5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
T5_ID = "google/t5-v1_1-large"
T5_REVISION = "a98b0fcd0b8137ded40cdf0c0cf0ee884e7c9726"
STYLE_ID = "AnnaWegmann/Style-Embedding"
STYLE_REVISION = "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"
WEIGHTS = Path.home() / ".cache/huggingface/hub/models--tinystyler--tinystyler/snapshots/2a879107b2ec342e57170b82cdc344d5179fa32b/tinystyler_model_weights.pt"
EXAMPLES = ROOT / "experiments/EXP-20261123-004-tinystyler-pretrained/metrics/style_examples.json"
STEPS = 60
LR = 1e-5
WORD_RE = re.compile(r"[a-z0-9']+")


class TinyStyler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = T5ForConditionalGeneration.from_pretrained(T5_ID, revision=T5_REVISION, local_files_only=True)
        self.proj = torch.nn.Linear(768, self.model.config.d_model)

    def forward(self, input_ids, attention_mask, style, labels):
        style_embed = self.proj(style)
        if style_embed.ndim == 2:
            style_embed = style_embed.unsqueeze(1)
        inputs = self.model.get_input_embeddings()(input_ids)
        inputs = torch.cat([style_embed, inputs], dim=1)
        mask = torch.cat([torch.ones(attention_mask.shape[0], 1, device=attention_mask.device, dtype=attention_mask.dtype), attention_mask], dim=1)
        return self.model(inputs_embeds=inputs, attention_mask=mask, labels=labels)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_style(device: str) -> torch.Tensor:
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))["examples"]
    tokenizer = AutoTokenizer.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(STYLE_ID, revision=STYLE_REVISION, local_files_only=True).to(device).eval()
    vectors = []
    for row in examples:
        encoded = tokenizer(row["text"], truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vectors.append((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1))
    vector = torch.cat(vectors, dim=0).mean(dim=0).float().cpu()
    del model
    torch.cuda.empty_cache()
    return vector


def usable(rows: list[dict]) -> tuple[list[dict], dict]:
    kept = []
    jaccard, missing_digits, new_digits = [], [], []
    for row in rows:
        source = set(WORD_RE.findall(row["target"].lower()))
        para = set(WORD_RE.findall(row["paraphrase"].lower()))
        content = {token for token in source if len(token) > 3}
        overlap = content & para
        if content and not overlap:
            continue
        score = len(source & para) / max(1, len(source | para))
        source_digits = set(re.findall(r"\d+", row["target"]))
        para_digits = set(re.findall(r"\d+", row["paraphrase"]))
        jaccard.append(score)
        missing_digits.append(len(source_digits - para_digits))
        new_digits.append(len(para_digits - source_digits))
        kept.append(row)
    summary = {
        "kept": len(kept),
        "dropped_unrelated": len(rows) - len(kept),
        "mean_jaccard": round(sum(jaccard) / len(jaccard), 3) if jaccard else None,
        "mean_missing_digits": round(sum(missing_digits) / len(missing_digits), 3) if missing_digits else None,
        "mean_new_digits": round(sum(new_digits) / len(new_digits), 3) if new_digits else None,
    }
    return kept, summary


def main() -> None:
    device = "cuda"
    rows = [json.loads(line) for line in (EXP / "raw" / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, summary = usable(rows)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    if len(rows) < 32:
        raise SystemExit(f"too few pairs: {len(rows)}")
    style = mean_style(device)
    if style.shape != (768,):
        raise SystemExit(f"unexpected style shape {tuple(style.shape)}")
    torch.save({"style": style, "examples": "EXP-20261123-004 style examples, not the training targets"}, EXP / "metrics" / "style_vector.pt")
    model = TinyStyler()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.to(device)
    model.model.gradient_checkpointing_enable()
    model.train()
    tokenizer = AutoTokenizer.from_pretrained(T5_ID, revision=T5_REVISION, legacy=True, local_files_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    watched = model.proj.weight
    start = watched.detach().float().cpu().clone()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    checks = {"missing_keys": len(missing), "unexpected_keys": len(unexpected), "proj_shape": list(model.proj.weight.shape)}
    for step in range(STEPS):
        row = rows[step % len(rows)]
        encoded = tokenizer(row["paraphrase"], truncation=True, max_length=96, return_tensors="pt")
        labels = tokenizer(row["target"], truncation=True, max_length=96, return_tensors="pt")["input_ids"].to(device)
        output = model(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device),
            style=style.to(device).unsqueeze(0),
            labels=labels,
        )
        output.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if step == 0:
            checks["grad_norm"] = float(grad_norm)
            checks["proj_grad_abs"] = float(model.proj.weight.grad.detach().abs().sum())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(output.loss.detach()))
        if step == 0:
            checks["first_step_weight_delta"] = float((watched.detach().float().cpu() - start).abs().sum())
        if step % 10 == 0 or step == STEPS - 1:
            print("step", step, round(losses[-1], 4), flush=True)
    out = Path(r"D:\hf-models\tinystyler\author\EXP-20261125-003\tinystyler_author.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {key: value.detach().float().cpu() for key, value in model.state_dict().items()}
    torch.save(cpu_state, out)
    (EXP / "raw" / "checkpoint_path.txt").write_text(str(out), encoding="utf-8")
    report = {
        **summary, **checks, "steps": STEPS, "learning_rate": LR, "loss_last": losses[-1],
        "source_weights_sha256": sha256(WEIGHTS), "trained_sha256": sha256(out),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "adaptation": "published TinyStyler checkpoint, author STYLE vector, paraphrase-to-authentic targets; not the original training schedule",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if checks["grad_norm"] == 0 or checks["first_step_weight_delta"] == 0:
        raise SystemExit("TinyStyler step did not change the model")


if __name__ == "__main__":
    main()
