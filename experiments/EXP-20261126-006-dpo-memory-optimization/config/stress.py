"""Longer-sequence stress test. The sequences are training text, not preference pairs."""
import json
import time
from pathlib import Path

import torch

from probe import (
    PINNED,
    dpo_backward,
    enable_checkpoint,
    grad_norm,
    load,
    memory,
    pack,
    use_cudnn_attention,
    chunked_logprob,
)
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LONGEST = ROOT / "experiments/EXP-20261110-009-serialization-context-feasibility/config/longest_written.json"


def main() -> None:
    use_cudnn_attention()
    row = json.loads(LONGEST.read_text(encoding="utf-8"))
    assert row["split"] == "train" and row["tokens"] == 13494
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write the article."}], tokenize=False, add_generation_prompt=True,
    )
    model = load(tokenizer)
    enable_checkpoint(model)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=5e-6)
    records = []
    for limit in (8192, 13494, 16384):
        chosen = pack(tokenizer, prompt, row["row"]["output"], limit)
        rejected = pack(tokenizer, prompt, row["row"]["output"][:1500], limit)
        if chosen["tokens"] < limit - 32 and limit > 13494:
            records.append({"limit": limit, "status": "document_shorter_than_limit", "chosen_tokens": chosen["tokens"]})
            break
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            with torch.no_grad():
                chosen_ref = float(chunked_logprob(model, chosen))
                rejected_ref = float(chunked_logprob(model, rejected))
            result = dpo_backward(model, chosen, rejected, chosen_ref, rejected_ref, chunked_logprob)
            finite = all(torch.isfinite(tensor).all() for tensor in result["grads"].values())
            torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
            optimizer.step()
            record = {
                "limit": limit,
                "kind": "train_document_stress",
                "source_line": row["row"]["source_line"],
                "split": row["split"],
                "chosen_tokens": chosen["tokens"],
                "rejected_tokens": rejected["tokens"],
                "seconds": round(time.perf_counter() - started, 2),
                "grad_finite": finite,
                "grad_norm": grad_norm(result["grads"]),
                "loss": result["loss"],
                **memory(),
                "status": "ok",
            }
        except torch.cuda.OutOfMemoryError as exc:
            record = {"limit": limit, "status": "oom", "error": str(exc).splitlines()[0][:200]}
            torch.cuda.empty_cache()
        records.append(record)
        print("stress", record.get("limit"), record.get("status"), record.get("chosen_tokens"), record.get("peak_allocated_mib"), record.get("nvidia_used_mib"), record.get("seconds"), flush=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if record.get("status") != "ok" or record.get("nvidia_used_mib", 0) >= 15000 or record.get("seconds", 0) > 90:
            break
    (EXP / "metrics" / "stress.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    del model, optimizer
    torch.cuda.empty_cache()
    print("stress_done", flush=True)


if __name__ == "__main__":
    main()
