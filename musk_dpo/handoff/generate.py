"""Write a post in Elon Musk's style with the best Musk DPO adapter (DPO mixed, December 1).

    python musk_dpo/handoff/generate.py --brief "announcing that the next Starship flight is in about two weeks" --words 15

The adapter sits on plain Llama 3.1 8B Instruct (4-bit, same revision as training). It was trained on prompts of the
form "Write a post <brief>. Make it a single social media post of about <N> words.", so give a short description of
what the post should say, not a question. Needs a CUDA GPU (Colab T4 or better); the base model downloads from
Hugging Face and is covered by the Llama 3.1 license. Output is synthetic: never present it as something Musk wrote.
"""
import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
ADAPTER = HERE / "dpo-mixed" / "adapter"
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
    """The DPO models often open with a lone curly quote (a known habit, see the round 2 report). Remove wrappers."""
    t = text.strip()
    if t[:1] in "\"“" and t.count(t[0]) % 2 == 1:
        t = t[1:].lstrip()
    if len(t) > 1 and t[0] in "\"“" and t[-1] in "\"”":
        t = t[1:-1].strip()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brief", required=True, help='what the post should say, e.g. "announcing that FSD v13 rolls out this week"')
    ap.add_argument("--words", type=int, default=18, help="target length; Elon's median is about 18 words")
    ap.add_argument("--n", type=int, default=1, help="how many versions to write")
    ap.add_argument("--seed", type=int, default=G.SEED)
    ap.add_argument("--base", action="store_true", help="plain Llama without the adapter, to compare")
    ap.add_argument("--skip-hash-check", action="store_true")
    a = ap.parse_args()

    adapter = None
    if not a.base:
        assert (ADAPTER / "adapter_model.safetensors").exists(), "adapter missing: run `git lfs pull` first"
        ident = json.loads((HERE / "dpo-mixed" / "IDENTITY.json").read_text(encoding="utf-8"))
        if not a.skip_hash_check:
            got = adapter_hash(ADAPTER)
            assert got == ident["adapter_dir_sha256"], f"adapter files changed: {got} != {ident['adapter_dir_sha256']}"
        adapter = str(ADAPTER)
    model, tok = G.load(G.BASE_MODEL, G.BASE_REVISION, adapter)
    prompt = build_prompt(a.brief, a.words)
    print("prompt:", prompt)
    for k in range(a.n):
        text, _ = G.generate(model, tok, prompt, a.seed + k)
        print(f"\n[{k + 1}] {tidy(text)}")


if __name__ == "__main__":
    main()
