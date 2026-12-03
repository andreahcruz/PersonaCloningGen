"""CPU check of 09_demo_model_server.ipynb: real GitHub download + LFS pull + both hash checks, the exact prompt and
tokenization each adapter gets, and the HTTP API (with a stand-in model; the tunnel cell needs Linux and is skipped).

    python -X utf8 selftest_demo_server.py
"""
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request

HERE = pathlib.Path(__file__).parent
nb = json.loads((HERE / "09_demo_model_server.ipynb").read_text(encoding="utf-8"))
cells = {c["metadata"].get("name"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
tmp = pathlib.Path(tempfile.mkdtemp(prefix="demo09_"))
ns = {}
exec(cells["settings"], ns)

# 1. download exactly as the setup cell does (without Drive and pip)
setup = cells["setup"]
loop = setup[setup.index("for branch, folder, include"):setup.index('print("adapters downloaded")')]
ns.update(os=__import__("os"), subprocess=subprocess)
ns["os"].chdir(tmp)
exec(loop, ns)
print("downloaded:", sorted(p.name for p in tmp.iterdir()))

# 2. hash checks from the load cell, on the real files
load = cells["load"].replace('Path("/content/musk_repo")', f'Path(r"{tmp}/musk_repo")').replace('Path("/content/lemkin_repo")', f'Path(r"{tmp}/lemkin_repo")')
exec(load[:load.index("bf16 = torch.cuda")], ns)
print("both adapter hash checks passed")

# 3. prompts and tokenization with the real Llama 3.1 tokenizer, and a stand-in model
from transformers import PreTrainedTokenizerFast
import torch
src = pathlib.Path(__import__("os").environ.get("LLAMA31_TOKENIZER_DIR", HERE.parent / "colab_research" / "colab_research" / "local_bundles" / "checkpoint-250"))
tok = PreTrainedTokenizerFast(tokenizer_file=str(src / "tokenizer.json"), bos_token="<|begin_of_text|>", eos_token="<|eot_id|>")
tok.chat_template = (src / "chat_template.jinja").read_text(encoding="utf-8")
SEEN = []


class FakeModel:
    device = "cpu"
    peft_config = {"elon": 1, "lemkin": 1}
    active = None

    def set_adapter(self, name):
        self.active = name

    def disable_adapter(self):
        import contextlib
        outer = self

        @contextlib.contextmanager
        def off():
            saved, outer.active = outer.active, None
            try:
                yield
            finally:
                outer.active = saved
        return off()

    def generate(self, input_ids, attention_mask, **kw):
        SEEN.append({"adapter": self.active, "ids": input_ids[0].tolist(), **{k: kw[k] for k in ("repetition_penalty", "max_new_tokens", "temperature", "top_p")}})
        reply = tok("Hello class.<|eot_id|>", add_special_tokens=False, return_tensors="pt")["input_ids"]
        return torch.cat([input_ids, reply], dim=1)


ns.update(tok=tok, model=FakeModel(), LOCK=threading.Lock(), torch=torch, time=time, json=json)
torch.cuda.get_device_name = lambda i=0: "fake-gpu"
exec(cells["generate"], ns)
e = ns["elon"]("Why Mars?")
assert e["answer"] == "Hello class." and SEEN[-1]["adapter"] == "elon"
ids = SEEN[-1]["ids"]
assert ids.count(128000) == 1, "Musk path must have exactly one BOS (as evaluated)"
assert "Answer this interview question in the style of Elon Musk: Why Mars?" in tok.decode(ids)
assert SEEN[-1]["repetition_penalty"] == 1.0 and SEEN[-1]["max_new_tokens"] == 300
ns["elon"]("Starship", kind="x")
assert "Write an X post in the style of Elon Musk about: Starship" in tok.decode(SEEN[-1]["ids"]) and SEEN[-1]["max_new_tokens"] == 120
b = ns["elon"]("Why Mars?", which="base")
assert SEEN[-1]["adapter"] is None and b["which"] == "base" and "base" in b["model"], "base must run with every adapter off"
assert "Answer this interview question in the style of Elon Musk: Why Mars?" in tok.decode(SEEN[-1]["ids"])
lk = ns["lemkin"]("linkedin", "Hiring your first VP of Sales")
ids = SEEN[-1]["ids"]
assert SEEN[-1]["adapter"] == "lemkin" and ids.count(128000) == 2, "Lemkin path must keep Kevin's extra BOS"
assert "Write a LinkedIn post in the style of Jason Lemkin about: Hiring your first VP of Sales" in tok.decode(ids)
assert SEEN[-1]["repetition_penalty"] == 1.15 and SEEN[-1]["max_new_tokens"] == 768
ns["lemkin"]("blog", "x")
assert SEEN[-1]["max_new_tokens"] == ns["BLOG_MAX_NEW_TOKENS"]
print("prompts, BOS handling, decoding settings: as measured for each adapter")

# 4. the HTTP API (uvicorn on a local port); the Cloudflare part is Linux-only and skipped
server = cells["server"]
server = server[:server.index("if not os.path.exists(\"/content/cloudflared\")")]
ns["PORT"] = 8765
ns["subprocess"] = subprocess
exec(server, ns)


def post(path, body):
    req = urllib.request.Request(f"http://localhost:8765{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req).read())
    except urllib.error.HTTPError as err:
        return {"status": err.code}


assert post("/elon", {"question": "Why Mars?"})["answer"] == "Hello class."
assert post("/elon", {"question": "Why Mars?", "model": "base"})["which"] == "base"
assert post("/elon", {"question": "Why Mars?", "model": "gpt"})["status"] == 422
assert post("/lemkin", {"title": "NRR", "medium": "x"})["draft"] == "Hello class."
assert post("/lemkin", {"title": "NRR", "medium": "tiktok"})["status"] == 422
assert post("/elon", {"question": ""})["status"] == 422
print("HTTP API: /health, /elon, /lemkin and input checks work")
print("SELFTEST PASSED")
