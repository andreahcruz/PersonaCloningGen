"""Shared Colab cell text for notebooks 05 (PerFine) and 06 (LOGIC): a batched, cached, resumable LLM call layer.

Every model call is a task dict. Results are cached on Drive (calls.jsonl) under a hash of everything that defines the call, so
(a) a disconnected session resumes without redoing finished calls, (b) identical calls made by different branches of the method
(for example the plain and the knockout chain before they diverge) run once, and (c) cost can be totalled from the cache.
Adapter switching: adapter=True uses checkpoint-250, adapter=False uses the same weights with the adapter disabled (the base model).
"""

TOOLKIT = r'''
# Batched, cached, resumable LLM calls.
import contextlib, hashlib, json, time
import torch

CACHE_FILE = OUT / "calls.jsonl"
CACHE = {}
if CACHE_FILE.exists():
    for _line in open(CACHE_FILE, encoding="utf-8"):
        if _line.strip():
            _r = json.loads(_line)
            CACHE[_r["key"]] = _r
print(f"{len(CACHE)} model calls already cached in {CACHE_FILE}")

def prepare_tokenizer(tok):
    """Left padding with a pad token that is NOT a stop token (the repetition penalty looks at every input id, so a pad token
    equal to the end-of-turn token would make padded rows less likely to stop). Llama 3.1: <|finetune_right_pad_id|>;
    Qwen 2.5: <|endoftext|>."""
    tok.padding_side = "left"
    for cand in ("<|finetune_right_pad_id|>", "<|endoftext|>"):
        cid = tok.convert_tokens_to_ids(cand)
        if isinstance(cid, int) and cid >= 0 and cid != tok.unk_token_id and cid != tok.eos_token_id:
            tok.pad_token = cand
            break
    else:
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
    stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    assert tok.pad_token_id not in stops, "pad token equals a stop token"
    print("pad token:", tok.pad_token, tok.pad_token_id)


prepare_tokenizer(tokenizer)
# Engines: "main" = the generator (checkpoint-250 with the adapter on/off). An optional second model (the paper's Qwen2.5-14B
# critic) is registered by the notebook as ENGINES["critic"] = (model, tokenizer).
ENGINES = {"main": (model, tokenizer)}


def stop_ids(tok):
    ids = {tok.eos_token_id}
    for name in ("<|eot_id|>", "<|im_end|>"):
        eot = tok.convert_tokens_to_ids(name)
        if isinstance(eot, int) and eot >= 0 and eot != tok.unk_token_id:
            ids.add(eot)
    return [i for i in ids if i is not None]


def call_key(task):
    spec = [task["kind"], task["prompt"], bool(task["adapter"]), task["max_new"], task["temp"], task["top_p"], task["rep"], task["seed"]]
    if task.get("engine", "main") != "main":
        spec.append(task["engine"])                 # keeps the keys of main-engine calls unchanged
    return hashlib.sha256(json.dumps(spec).encode("utf-8")).hexdigest()


def _adapter_context(adapter):
    if adapter or not hasattr(model, "disable_adapter"):
        return contextlib.nullcontext()
    return model.disable_adapter()


def _run_batch(batch):
    t0 = batch[0]
    model, tokenizer = ENGINES[t0.get("engine", "main")]
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": t["prompt"]}], tokenize=False, add_generation_prompt=True)
             for t in batch]
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    torch.manual_seed(min(t["seed"] for t in batch))
    started = time.time()
    with torch.no_grad(), (_adapter_context(t0["adapter"]) if t0.get("engine", "main") == "main" else contextlib.nullcontext()):
        out = model.generate(**enc, max_new_tokens=t0["max_new"], do_sample=True, temperature=t0["temp"], top_p=t0["top_p"],
                             repetition_penalty=t0["rep"], eos_token_id=stop_ids(tokenizer), pad_token_id=tokenizer.pad_token_id)
    elapsed = time.time() - started
    stops = set(stop_ids(tokenizer))
    rows = []
    for i, t in enumerate(batch):
        new = out[i][enc["input_ids"].shape[1]:].tolist()
        cut, hit = len(new), False
        for pos, tid in enumerate(new):
            if tid in stops:
                cut, hit = pos + 1, True
                break
        text = tokenizer.decode(new[:cut], skip_special_tokens=True).strip()
        prompt_tokens = int(enc["attention_mask"][i].sum())
        rows.append({"key": t["key"], "kind": t["kind"], "adapter": bool(t["adapter"]), "engine": t.get("engine", "main"), "text": text, "new_tokens": cut,
                     "prompt_tokens": prompt_tokens, "stop_reason": "eos" if hit else "length_cap",
                     "seconds": round(elapsed / len(batch), 2), "batch_size": len(batch), "seed": t["seed"],
                     "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return rows


def run_tasks(tasks, batch_size=None):
    """Run the tasks that are not cached yet, in batches of similar length. Returns the cached rows aligned with `tasks`."""
    batch_size = batch_size or BATCH
    for t in tasks:
        t["key"] = call_key(t)
    todo = {}
    for t in tasks:
        if t["key"] not in CACHE:
            todo.setdefault(t["key"], t)
    groups = {}
    for t in todo.values():
        groups.setdefault((t.get("engine", "main"), bool(t["adapter"]), t["max_new"], t["temp"], t["top_p"], t["rep"]), []).append(t)
    for _, items in groups.items():
        items.sort(key=lambda t: len(t["prompt"]))
        i, size = 0, batch_size
        while i < len(items):
            batch = items[i:i + size]
            try:
                rows = _run_batch(batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                size = max(1, size // 2)
                print(f"out of memory: batch size reduced to {size}")
                continue
            with open(CACHE_FILE, "a", encoding="utf-8") as handle:
                for r in rows:
                    CACHE[r["key"]] = r
                    handle.write(json.dumps(r, ensure_ascii=False) + "\n")
                handle.flush()
            i += len(batch)
            print(f"  [{tasks[0]['kind']}] {i}/{len(items)} calls done ({rows[0]['seconds'] * len(batch):.0f} s for the last batch of {len(batch)})", flush=True)
    return [CACHE[t["key"]] for t in tasks]


def cost_summary():
    by = {}
    for r in CACHE.values():
        s = by.setdefault(r["kind"], {"calls": 0, "prompt_tokens": 0, "new_tokens": 0, "seconds": 0.0})
        s["calls"] += 1
        s["prompt_tokens"] += r["prompt_tokens"]
        s["new_tokens"] += r["new_tokens"]
        s["seconds"] += r["seconds"]
    for s in by.values():
        s["seconds"] = round(s["seconds"], 1)
    return by
'''
