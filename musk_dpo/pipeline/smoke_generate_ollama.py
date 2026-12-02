"""Smoke test on the laptop: runs notebook 07's OWN generation and judge cells, but with a local Ollama model in place of
the Colab models (default llama3.2:3b for both). Same prompts, same cleaning, same output schema. Labeled as a smoke
test: the real pilot uses Llama 3.1 8B (generator) and Qwen 2.5 7B (judge) on Colab.

    python -X utf8 smoke_generate_ollama.py --limit 20 --out ../smoke
"""
import argparse
import contextlib
import hashlib
import io
import json
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--out", default=str(ROOT / "smoke"))
    ap.add_argument("--mode", default="dpo_pairs", choices=["dpo_pairs", "briefs_only"])
    a = ap.parse_args()
    nb = json.loads((ROOT / "notebooks" / "07_musk_dpo_pilot.ipynb").read_text(encoding="utf-8"))
    cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_file = out / "calls.jsonl"
    cache = {}
    if cache_file.exists():
        for line in open(cache_file, encoding="utf-8"):
            r = json.loads(line)
            cache[r["key"]] = r

    def run_tasks(tasks, batch_size=None):
        rows = []
        for t in tasks:
            key = hashlib.sha256(json.dumps([t["kind"], t["prompt"], t["temp"], t["top_p"], t["seed"], a.model]).encode()).hexdigest()
            if key not in cache:
                body = {"model": a.model, "prompt": t["prompt"], "stream": False,
                        "options": {"temperature": t["temp"], "top_p": t["top_p"], "num_predict": t["max_new"], "seed": t["seed"]}}
                req = urllib.request.Request("http://localhost:11434/api/generate", method="POST", data=json.dumps(body).encode(),
                                             headers={"content-type": "application/json"})
                d = json.load(urllib.request.urlopen(req, timeout=600))
                cache[key] = {"key": key, "kind": t["kind"], "text": d["response"], "new_tokens": d.get("eval_count", 0),
                              "prompt_tokens": d.get("prompt_eval_count", 0), "seconds": round(d.get("total_duration", 0) / 1e9, 2)}
                with open(cache_file, "a", encoding="utf-8") as h:
                    h.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
            rows.append(cache[key])
        print(f"  [{tasks[0]['kind'] if tasks else '-'}] {len(tasks)} calls", flush=True)
        return rows

    def cost_summary():
        by = {}
        for r in cache.values():
            s = by.setdefault(r["kind"], {"calls": 0, "prompt_tokens": 0, "new_tokens": 0, "seconds": 0.0})
            s["calls"] += 1; s["prompt_tokens"] += r["prompt_tokens"]; s["new_tokens"] += r["new_tokens"]; s["seconds"] += r["seconds"]
        return by

    import torch
    tmp_root = out / "drive"
    (tmp_root / "musk_dpo").mkdir(parents=True, exist_ok=True)
    for f in ("pilot_input.jsonl", "eval_input.jsonl"):
        (tmp_root / "musk_dpo" / f).write_bytes((ROOT / "data" / f).read_bytes())
    ns = {"ROOT": tmp_root}
    exec(cells["settings"].replace('MODE = "dpo_pairs"', f'MODE = "{a.mode}"', 1), ns)
    ns["LIMIT"] = a.limit
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cells["drive"], ns)
    exec(cells["inputs"], ns)
    exec(cells["prompts"], ns)
    exec(cells["helpers"], ns)
    ns.update(run_tasks=run_tasks, cost_summary=cost_summary, torch=torch, ENGINES={}, prepare_tokenizer=lambda tok: None,
              judge_model=object(), judge_tok=object())
    exec(cells["generate"], ns)
    exec(cells["judge"], ns)
    exec(cells["save"], ns.__class__(ns, GEN_MODEL_ID=a.model + " (smoke test)", JUDGE_MODEL_ID=a.model + " (smoke test)"))
    print("smoke generations in", ns["OUT"] / "generations.jsonl")


if __name__ == "__main__":
    main()
