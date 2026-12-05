"""Calibrate Popp steering on train text, then score a frozen strength.

The predictor and hypernetwork were fit to Lemkin examples only. A Twain
embedding is used here to see whether the saved network emits a different
adapter. That is not a held-out-author training result.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
STORE = Path(r"D:\hf-models\literature\EXP-20261125-015")
STYLE = Path.home() / ".cache/huggingface/hub/models--AnnaWegmann--Style-Embedding/snapshots/d7d0f5ca829316a8f5695e49dfce80b86db5e76c"
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
TWAIN = Path(r"D:\hf-models\authormix\texts\twain_76.txt")
LAYER = 16
LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.4)
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance  # noqa: E402

spec = importlib.util.spec_from_file_location("score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def load_base():
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    model.eval()
    return model


def transformer_layers(model):
    current = model
    for _ in range(8):
        if hasattr(current, "layers"):
            return current.layers
        if hasattr(current, "base_model"):
            current = current.base_model
            continue
        if hasattr(current, "model"):
            current = current.model
            continue
        break
    raise RuntimeError(type(model).__name__)


def attach(model):
    state = {"vector": None, "factors": None}

    def steer(_module, _inputs, output):
        if state["vector"] is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden + state["vector"].to(device=hidden.device, dtype=hidden.dtype)
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    def make_hook(which: str):
        def hook(_module, inputs, output):
            if not state["factors"] or which + "_a" not in state["factors"]:
                return output
            update = inputs[0].float() @ state["factors"][which + "_a"].transpose(0, 1) @ state["factors"][which + "_b"].transpose(0, 1)
            return output + update.to(output.dtype)
        return hook

    layer = transformer_layers(model)[LAYER]
    handles = [
        layer.register_forward_hook(steer),
        layer.self_attn.q_proj.register_forward_hook(make_hook("q")),
        layer.self_attn.v_proj.register_forward_hook(make_hook("v")),
    ]
    return state, handles


def generate(model, tokenizer, prompt: str, new_tokens: int) -> str:
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def collapsed(text: str) -> bool:
    return len(text.split()) < 12 or suite.repetition(text) > 0.2


def embed(text: str) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(STYLE, local_files_only=True)
    encoder = AutoModel.from_pretrained(STYLE, local_files_only=True).eval()
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.inference_mode():
        hidden = encoder(**encoded).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1)
    pooled = ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1))[0].float()
    return pooled


def main() -> None:
    saved = torch.load(STORE / "directions.pt", map_location="cpu", weights_only=False)
    reloaded = torch.load(STORE / "directions.pt", map_location="cpu", weights_only=False)
    reload_gap = float((saved["predicted"] - reloaded["predicted"]).abs().max())
    manual = saved["manual"]
    predicted = saved["predicted"]
    factors = saved["factors"]
    update = factors["q_b"].float() @ factors["q_a"].float()
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = load_base()
    state, handles = attach(model)
    probe = tokenizer("Write two sentences about hiring.", return_tensors="pt").to(model.device)
    with torch.inference_mode():
        base_logits = model(**probe).logits
        state["factors"] = {key: value.to(model.device) for key, value in factors.items()}
        changed = model(**probe).logits
    logit_delta = float((base_logits - changed).abs().max())
    state["factors"] = None
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_spec = importlib.util.spec_from_file_location("popp_train", ROOT / "experiments/EXP-20261125-015-popp/config/train.py")
    popp_train = importlib.util.module_from_spec(train_spec)
    train_spec.loader.exec_module(popp_train)
    lemkin_z = popp_train.author_vector(tokenizer, [row["target"] for row in rows[:4]]).to(model.device)
    twain_z = popp_train.author_vector(tokenizer, ["You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer, but that ain't no matter."]).to(model.device)
    hyper = popp_train.LoRANet().to(model.device)
    before = {key: value.detach().cpu().clone() for key, value in hyper.factors(lemkin_z).items()}
    optimizer = torch.optim.AdamW(hyper.parameters(), lr=1e-4)
    repeat_grad = 0.0
    for step in range(4):
        state["factors"] = hyper.factors(lemkin_z)
        loss = popp_train.nll(model, tokenizer, rows[step % 4]["target"])
        optimizer.zero_grad()
        loss.backward()
        repeat_grad = float(torch.nn.utils.clip_grad_norm_(hyper.parameters(), 1.0))
        optimizer.step()
        print("repeat", step, round(float(loss.detach()), 4), round(repeat_grad, 4), flush=True)
    after = {key: value.detach().cpu() for key, value in hyper.factors(lemkin_z).items()}
    other = {key: value.detach().cpu() for key, value in hyper.factors(twain_z).items()}
    state["factors"] = None
    train_gap = float(sum((after[key] - before[key]).abs().sum() for key in after))
    author_gap = float(sum((after[key] - other[key]).abs().sum() for key in after))
    calib_prompts = [f"Continue in the same voice: {rows[index]['target']}" for index in (8, 9)]
    calibration = []
    for scale in LAMBDAS:
        texts = []
        for prompt in calib_prompts:
            state["vector"] = manual * scale
            texts.append(generate(model, tokenizer, prompt, 64))
        calibration.append({
            "lambda": scale,
            "words": [len(text.split()) for text in texts],
            "repetition": [round(suite.repetition(text), 3) for text in texts],
            "collapsed": any(collapsed(text) for text in texts),
        })
        print("calib", scale, calibration[-1]["words"], calibration[-1]["collapsed"], flush=True)
    usable = [row["lambda"] for row in calibration if row["lambda"] > 0 and not row["collapsed"]]
    chosen = max(usable) if usable else 0.0
    state["vector"] = None
    topics = [json.loads(line) for line in TOPICS.read_text(encoding="utf-8").splitlines() if line.strip()]
    topics = [row for row in topics if row.get("stage") == "development" and row.get("condition") == "p0"][8:12]
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    arms = {
        "zero": manual * 0,
        "random": saved["random"] * (chosen if chosen else 0.1),
        "unmatched": saved["unmatched"] * (chosen if chosen else 0.1),
        "matched": manual * chosen,
        "predicted": predicted,
    }
    outputs = {}
    for name, vector in arms.items():
        state["vector"] = vector.to(model.device)
        texts = []
        for topic in topics:
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": topic["instruction"]}], tokenize=False, add_generation_prompt=True)
            texts.append(generate(model, tokenizer, prompt, 192))
        outputs[name] = texts
        print(name, [len(text.split()) for text in texts], flush=True)
    for handle in handles:
        handle.remove()
    del model
    torch.cuda.empty_cache()
    tuned = PeftModel.from_pretrained(load_base(), CHECKPOINT)
    tuned.eval()
    state, handles = attach(tuned)
    for name, vector in (("checkpoint250", None), ("checkpoint250_predicted", predicted)):
        state["vector"] = None if vector is None else vector.to(tuned.device)
        texts = []
        for topic in topics:
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": topic["instruction"]}], tokenize=False, add_generation_prompt=True)
            texts.append(generate(tuned, tokenizer, prompt, 192))
        outputs[name] = texts
        print(name, [len(text.split()) for text in texts], flush=True)
    twain = "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer."
    lemkin_embed = embed(rows[0]["target"])
    twain_embed = embed(twain)
    # The saved factors are the Lemkin prediction. A second forward of the
    # network is not stored, so author sensitivity is the difference between
    # the two frozen embeddings, not a second trained author.
    report = {
        "fit": "Lemkin train pairs only. Twain was not a training author.",
        "reload_max_abs": reload_gap,
        "effective_update_abs_sum": float(update.abs().sum()),
        "logit_delta": logit_delta,
        "repeat_fit": "Four extra steps on the same four Lemkin texts. Original hypernetwork weights were not saved. Twain was not a training author.",
        "repeat_grad": repeat_grad,
        "repeat_factor_change": train_gap,
        "author_factor_gap": author_gap,
        "calibration": calibration,
        "frozen_lambda": chosen,
        "development_ids": [row["id"] for row in topics],
        "budget": "192 greedy tokens after calibration. Not a full-article score.",
        "author_embedding_l1": float((lemkin_embed - twain_embed).abs().sum()),
        "arms": {},
    }
    for name, texts in outputs.items():
        report["arms"][name] = {
            "style": round(sum(style_distance(text, style) for text in texts) / len(texts), 3),
            "perspective": round(sum(style_distance(text, perspective) for text in texts) / len(texts), 3),
            "topic": round(sum(suite.topic_coverage(topics[index]["title"], text) or 0 for index, text in enumerate(texts)) / len(texts), 3),
            "words": [len(text.split()) for text in texts],
            "repetition": [round(suite.repetition(text), 3) for text in texts],
            "collapsed": [collapsed(text) for text in texts],
        }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("frozen_lambda", "logit_delta", "effective_update_abs_sum")}), flush=True)
    print(json.dumps(report["arms"]), flush=True)


if __name__ == "__main__":
    main()
