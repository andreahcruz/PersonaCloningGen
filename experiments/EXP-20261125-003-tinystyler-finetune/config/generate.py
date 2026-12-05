"""Rewrite the six frozen inputs with the official and author-specific TinyStyler checkpoints."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration, set_seed

EXP = Path(__file__).resolve().parents[1]
PRIOR = Path(__file__).resolve().parents[2] / "EXP-20261123-004-tinystyler-pretrained"
T5_ID = "google/t5-v1_1-large"
T5_REVISION = "a98b0fcd0b8137ded40cdf0c0cf0ee884e7c9726"
FILES = {
    "pretrained": Path.home() / ".cache/huggingface/hub/models--tinystyler--tinystyler/snapshots/2a879107b2ec342e57170b82cdc344d5179fa32b/tinystyler_model_weights.pt",
    "similarity": Path(r"D:\hf-models\tinystyler\tinystyler_sim_model_weights.pt"),
    "author": Path(r"D:\hf-models\tinystyler\author\EXP-20261125-003\tinystyler_author.pt"),
}


class TinyStyler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = T5ForConditionalGeneration.from_pretrained(T5_ID, revision=T5_REVISION, local_files_only=True)
        self.proj = torch.nn.Linear(768, self.model.config.d_model)

    def generate(self, input_ids, attention_mask, style, **kwargs):
        styled = self.proj(style.unsqueeze(1))
        embeds = torch.cat([styled, self.model.get_input_embeddings()(input_ids)], dim=1)
        mask = torch.cat([torch.ones(embeds.shape[0], 1, device=attention_mask.device), attention_mask], dim=1)
        return self.model.generate(inputs_embeds=embeds, attention_mask=mask, **kwargs)


def main() -> None:
    device = "cuda"
    style = torch.load(EXP / "metrics" / "style_vector.pt", map_location="cpu", weights_only=True)["style"]
    frozen = json.loads((PRIOR / "metrics" / "frozen_inputs.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(T5_ID, revision=T5_REVISION, legacy=True, local_files_only=True)
    out = EXP / "raw" / "generations.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for name, path in FILES.items():
            model = TinyStyler()
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=False)
            model.to(device).eval()
            for row in frozen["inputs"]:
                batch = tokenizer([row["text"]], truncation=True, return_tensors="pt").to(device)
                set_seed(42)
                with torch.inference_mode():
                    output = model.generate(
                        **batch, style=style.to(device).unsqueeze(0),
                        do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=128,
                    )
                text = tokenizer.decode(output[0], skip_special_tokens=True).strip()
                source_digits = set(re.findall(r"\d+", row["text"]))
                output_digits = set(re.findall(r"\d+", text))
                record = {
                    "arm": name, "input_id": row["id"], "source": row["text"], "output": text,
                    "words": len(text.split()), "missing_digits": sorted(source_digits - output_digits),
                    "new_digits": sorted(output_digits - source_digits),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(name, row["id"], record["words"], flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
