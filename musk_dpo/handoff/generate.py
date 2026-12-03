"""Write in Elon Musk's style with a trained Musk adapter.

    # best model (SFT, December 2): an X post from a topic, like the Lemkin handoff
    python musk_dpo/handoff/generate.py --title "Why Starship needs to be fully reusable"
    # answer an interview question
    python musk_dpo/handoff/generate.py --question "What is the biggest risk for AI in the next five years?"
    # a post from a content brief, with a target length
    python musk_dpo/handoff/generate.py --brief "announcing that the next Starship flight is in about two weeks" --words 15
    # the older DPO-mixed adapter, or plain Llama to compare
    python musk_dpo/handoff/generate.py --model dpo-mixed --brief "..."      |   --base

Needs a CUDA GPU (Colab T4 or better); the base model downloads from Hugging Face and is covered by the Llama 3.1
license. Output is synthetic: never present it as something Musk wrote.
"""
import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
MODELS = {"sft": HERE / "sft", "dpo-mixed": HERE / "dpo-mixed"}
X_TITLE = "Write an X post in the style of Elon Musk about: {title}"
INTERVIEW = "Answer this interview question in the style of Elon Musk: {question}"
sys.path.insert(0, str(HERE.parent / "scripts"))
import generate_eval_outputs as G  # noqa: E402  same loading and decoding as the evaluation


def adapter_hash(folder):
    h = hashlib.sha256()
    for f in sorted(folder.iterdir()):
        if f.is_file():
            h.update(f.name.encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def build_prompt(brief, words):
    brief = brief.strip().rstrip(".")
    if not brief.lower().startswith("write a post"):
        brief = "Write a post " + brief
    return f"{brief}. Make it a single social media post of about {words} words."


def tidy(text):
    """The DPO-mixed model often opens with a lone curly quote (see the round 2 report). Remove wrappers."""
    t = text.strip()
    if t[:1] in "\"“" and t.count(t[0]) % 2 == 1:
        t = t[1:].lstrip()
    if len(t) > 1 and t[0] in "\"“" and t[-1] in "\"”":
        t = t[1:-1].strip()
    return t


def main():
    ap = argparse.ArgumentParser()
    task = ap.add_mutually_exclusive_group(required=True)
    task.add_argument("--title", help="topic for an X post (Lemkin-style instruction)")
    task.add_argument("--question", help="an interview question to answer")
    task.add_argument("--brief", help='what the post should say, e.g. "announcing that FSD v13 rolls out this week"')
    ap.add_argument("--words", type=int, default=18, help="target length for --brief (Elon's median is about 18 words)")
    ap.add_argument("--model", choices=tuple(MODELS), default="sft")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default 120 for posts, 300 for interview answers")
    ap.add_argument("--n", type=int, default=1, help="how many versions to write")
    ap.add_argument("--seed", type=int, default=G.SEED)
    ap.add_argument("--base", action="store_true", help="plain Llama without an adapter, to compare")
    ap.add_argument("--skip-hash-check", action="store_true")
    a = ap.parse_args()

    adapter = None
    if not a.base:
        d = MODELS[a.model]
        assert (d / "adapter" / "adapter_model.safetensors").exists(), "adapter missing: run `git lfs pull` first"
        ident = json.loads((d / "IDENTITY.json").read_text(encoding="utf-8"))
        if not a.skip_hash_check:
            got = adapter_hash(d / "adapter")
            assert got == ident["adapter_dir_sha256"], f"adapter files changed: {got} != {ident['adapter_dir_sha256']}"
        adapter = str(d / "adapter")
    if a.title:
        prompt = X_TITLE.format(title=a.title.strip())
    elif a.question:
        prompt = INTERVIEW.format(question=a.question.strip())
    else:
        prompt = build_prompt(a.brief, a.words)
    G.DECODING["max_new_tokens"] = a.max_new_tokens or (300 if a.question else 120)
    model, tok = G.load(G.BASE_MODEL, G.BASE_REVISION, adapter)
    print("prompt:", prompt)
    for k in range(a.n):
        text, _ = G.generate(model, tok, prompt, a.seed + k)
        print(f"\n[{k + 1}] {tidy(text)}")


if __name__ == "__main__":
    main()
