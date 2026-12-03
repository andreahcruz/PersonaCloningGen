"""Download the Musk SFT adapter (Git LFS, branch vb-musk-dpo-data) into models/elon-sft/adapter and check it.

    python models/elon-sft/fetch_adapter.py

No git or git-lfs needed: it uses GitHub's public media URLs. The sha256 values are the ones in
musk_dpo/handoff/sft/IDENTITY.json on that branch.
"""
import hashlib
import pathlib
import urllib.request

BASE = "https://media.githubusercontent.com/media/andreahcruz/PersonaCloningGen/vb-musk-dpo-data/musk_dpo/handoff/sft/adapter/"
RAW = "https://raw.githubusercontent.com/andreahcruz/PersonaCloningGen/vb-musk-dpo-data/musk_dpo/handoff/sft/adapter/"
FILES = {
    "adapter_model.safetensors": (BASE, "c3cf342f5cc1ec4058b9e7232d996e169ff9619ba28de38b121032ef650059b7"),
    "adapter_config.json": (RAW, "23abb3d27255a39e03006342b04fb48b855c7dc5acc8071669b4b39a8e73e4ca"),
}
OUT = pathlib.Path(__file__).resolve().parent / "adapter"


def main():
    OUT.mkdir(exist_ok=True)
    for name, (base, expected) in FILES.items():
        target = OUT / name
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            print("downloading", name)
            urllib.request.urlretrieve(base + name, target)
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != expected:
            raise SystemExit(f"{name}: sha256 {got} does not match {expected} (download failed or the branch changed)")
        print("ok", name, got[:12])
    print("adapter ready in", OUT)


if __name__ == "__main__":
    main()
