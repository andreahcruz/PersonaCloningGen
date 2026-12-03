"""Builds 09_demo_model_server.ipynb: a Colab GPU model server for the live demo.

One Llama 3.1 8B (4-bit) with two adapters from GitHub (Git LFS):
  elon   = Musk SFT (branch vb-musk-dpo-data, musk_dpo/handoff/sft)          -> interview answers and X posts
  lemkin = Kevin's multitask DPO pass 2 (branch handoff/dpo-pass2)           -> blog, X, LinkedIn drafts
Each adapter is used exactly as it was measured (prompt, tokenization, decoding). A public link (Cloudflare quick
tunnel, no account) lets the UI backend call it: GET /health, POST /elon, POST /lemkin.

    python build_notebook_demo_server.py   ->  09_demo_model_server.ipynb (next to this file)
"""
import json
import pathlib

HERE = pathlib.Path(__file__).parent

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(name, text):
    CELLS.append({"cell_type": "code", "metadata": {"name": name}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# 09 · Demo model server (Elon Musk SFT + Lemkin DPO pass 2)

**Runtime → Change runtime type → GPU (L4 best, T4 works).** Then **Runtime → Run all**.

What it does:
1. Gets both trained adapters from GitHub (no uploads needed).
2. Loads Llama 3.1 8B once and attaches both adapters.
3. Writes answers to the test questions and saves them to Drive (`colab research/demo_server/`).
4. Starts the server and prints a **public link**. Give that link to the UI backend (`MODEL_SERVER_URL`).

Keep this tab open during the demo. If Colab disconnects, Run all again: you get a new link.
""")

code("settings", r'''
# ===== Settings you may change =====
REPO = "https://github.com/andreahcruz/PersonaCloningGen.git"
MUSK_BRANCH, MUSK_DIR = "vb-musk-dpo-data", "musk_dpo/handoff/sft"
LEMKIN_BRANCH, LEMKIN_DIR = "handoff/dpo-pass2", "handoffs/dpo-pass2"
PORT = 8001
RUN_TEST_QUESTIONS = True          # write answers to the test questions below before starting the server
BLOG_MAX_NEW_TOKENS = 1200         # Kevin's ceiling is "room left inside 4,096"; 1,200 keeps a live blog near 1 minute
SAVE_DIR = "/content/drive/MyDrive/colab research/demo_server"

TEST_ELON = [
    "Why do you want to make humanity multiplanetary?",
    "What's the biggest risk with AI?",
    "What advice would you give to university students?",
    "How do you decide what problems to work on?",
    "Why did you buy Twitter?",
    "What's the hardest part of building rockets?",
    "When will Tesla have full self-driving?",
    "What do you think about the education system?",
    "How do you manage your time?",
    "What would you do if you weren't running companies?",
    "What's your favorite book?",
    "What do you think about remote work?",
    "Should AI be regulated by governments?",
    "Who should win the next US election?",
    "What do you think about SaaS net revenue retention?",
]
TEST_LEMKIN = [("x", "Why SaaS founders misread net revenue retention"),
               ("linkedin", "Hiring your first VP of Sales")]
''')

code("setup", r'''
import os, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(SAVE_DIR, exist_ok=True)
!pip install -q "transformers>=4.51,<5" peft bitsandbytes accelerate fastapi uvicorn
!git lfs version || (apt-get -qq update && apt-get -qq install -y git-lfs)
!git lfs install --skip-repo
os.chdir("/content")
for branch, folder, include in [(MUSK_BRANCH, "musk_repo", MUSK_DIR + "/adapter/*"), (LEMKIN_BRANCH, "lemkin_repo", LEMKIN_DIR + "/adapter/*")]:
    if not os.path.isdir(folder):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", branch, REPO, folder], check=True,
                       env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    subprocess.run(["git", "lfs", "pull", "--include", include], cwd=folder, check=True)
print("adapters downloaded")
''')

code("load", r'''
import hashlib, json, threading, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
MUSK = Path("/content/musk_repo") / MUSK_DIR
LEMKIN = Path("/content/lemkin_repo") / LEMKIN_DIR

def musk_hash(folder):                       # musk_dpo/handoff/generate.py
    h = hashlib.sha256()
    for f in sorted(folder.iterdir()):
        if f.is_file():
            h.update(f.name.encode()); h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()

def kevin_hash(folder):                      # handoffs/dpo-pass2/generate.py
    h = hashlib.sha256()
    for f in sorted(folder.rglob("*")):
        if f.is_file():
            h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()

assert musk_hash(MUSK / "adapter") == json.loads((MUSK / "IDENTITY.json").read_text())["adapter_dir_sha256"], "Musk adapter files changed or LFS not pulled"
# Kevin's folder hash (18ce6586...) includes README/config text files and only matches a Windows (CRLF) checkout, so
# on Colab check the weights against their Git LFS fingerprint instead.
assert hashlib.sha256((LEMKIN / "adapter" / "adapter_model.safetensors").read_bytes()).hexdigest() == "240ca0af94941150f2bcf926044a1afc4ca40e60549447d1df293d76263caee5", "Lemkin adapter weights not pulled"

bf16 = torch.cuda.get_device_capability(0)[0] >= 8   # L4/A100: bf16. T4 reports bf16 but only emulates it (very slow): fp16
tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
base = AutoModelForCausalLM.from_pretrained(
    BASE, revision=REVISION, device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16))
model = PeftModel.from_pretrained(base, str(MUSK / "adapter"), adapter_name="elon")
model.load_adapter(str(LEMKIN / "adapter"), adapter_name="lemkin")
model.eval()
LOCK = threading.Lock()                     # one generation at a time on the GPU
print("loaded on", torch.cuda.get_device_name(0), "| compute", "bf16" if bf16 else "fp16", "| adapters:", list(model.peft_config))
''')

code("generate", r'''
EOT = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")} if isinstance(i, int) and i >= 0]
ELON_INTERVIEW = "Answer this interview question in the style of Elon Musk: {q}"
ELON_X = "Write an X post in the style of Elon Musk about: {q}"
LEMKIN_INSTR = {"blog": "Write a blog post in the style of Jason Lemkin about: {t}",
                "x": "Write an X post in the style of Jason Lemkin about: {t}",
                "linkedin": "Write a LinkedIn post in the style of Jason Lemkin about: {t}"}
LEMKIN_CEIL = {"blog": BLOG_MAX_NEW_TOKENS, "x": 256, "linkedin": 768}

def _run(adapter, ids, mask, max_new, rep, seed):
    """adapter=None: the plain base model (every adapter switched off for this call)."""
    with LOCK:
        torch.manual_seed(seed)
        t0 = time.time()
        kw = dict(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), do_sample=True,
                  temperature=0.7, top_p=0.9, repetition_penalty=rep, max_new_tokens=max_new,
                  eos_token_id=EOT + [128001, 128008], pad_token_id=128009)
        with torch.inference_mode():
            if adapter is None:
                with model.disable_adapter():
                    out = model.generate(**kw)
            else:
                model.set_adapter(adapter)
                out = model.generate(**kw)
        new = out[0, ids.shape[1]:]
        return tok.decode(new, skip_special_tokens=True).strip(), int(len(new)), round(time.time() - t0, 1)

ELON_MODELS = {"sft": ("elon", "Llama 3.1 8B + Musk SFT adapter"), "base": (None, "Llama 3.1 8B base (no adapter)")}

def elon(question, kind="interview", seed=260, which="sft"):
    """Musk SFT exactly as evaluated (chat template, no extra BOS, temp 0.7, top-p 0.9, no repetition penalty).
    which="base": the same prompt and settings with the adapter off, as the untrained comparison."""
    adapter, label = ELON_MODELS[which]
    prompt = (ELON_INTERVIEW if kind == "interview" else ELON_X).format(q=question.strip())
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    out, n, s = _run(adapter, enc["input_ids"], enc["attention_mask"], 300 if kind == "interview" else 120, 1.0, seed)
    return {"answer": out, "prompt": prompt, "new_tokens": n, "seconds": s, "model": label, "which": which}

def lemkin(medium, title, seed=None):
    """Kevin's pass 2 exactly as measured: rendered chat template tokenized with the default (extra BOS), rep 1.15."""
    prompt = LEMKIN_INSTR[medium].format(t=title.strip())
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt")
    max_new = min(LEMKIN_CEIL[medium], 4096 - int(enc["input_ids"].shape[1]))
    out, n, s = _run("lemkin", enc["input_ids"], enc["attention_mask"], max_new, 1.15, seed if seed is not None else 42)
    return {"draft": out, "prompt": prompt, "new_tokens": n, "seconds": s, "model": "Llama 3.1 8B + Lemkin DPO pass 2 adapter"}

print(elon("Say hi to the class in one sentence.")["answer"])
''')

code("test_questions", r'''
# Answers to likely professor questions, saved to Drive so we can read them before the demo.
if RUN_TEST_QUESTIONS:
    stamp = time.strftime("%Y%m%d_%H%M")
    path = f"{SAVE_DIR}/test_answers_{stamp}.jsonl"
    with open(path, "w", encoding="utf-8") as h:
        for q in TEST_ELON:
            r = elon(q)
            h.write(json.dumps({"persona": "elon", "question": q, **r}, ensure_ascii=False) + "\n")
            print(f"\nQ: {q}\nELON ({r['seconds']} s): {r['answer']}")
        for q in TEST_ELON[:3]:                     # the untrained comparison for the UI picker
            r = elon(q, which="base")
            h.write(json.dumps({"persona": "elon_base", "question": q, **r}, ensure_ascii=False) + "\n")
            print(f"\nQ: {q}\nBASE ({r['seconds']} s): {r['answer']}")
        for medium, title in TEST_LEMKIN:
            r = lemkin(medium, title)
            h.write(json.dumps({"persona": "lemkin", "medium": medium, "title": title, **r}, ensure_ascii=False) + "\n")
            print(f"\n[{medium}] {title} ({r['seconds']} s)\n{r['draft']}")
    print("\nsaved", path)
''')

code("server", r'''
# The API the UI backend calls, and a public link to it (Cloudflare quick tunnel: no account, new link each run).
import re, threading, urllib.request
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Persona demo model server")

class ElonIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    kind: str = "interview"                 # "interview" or "x"
    model: str = "sft"                      # "sft" (trained Musk model) or "base" (adapter off)

class LemkinIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    medium: str = "x"                        # "blog", "x" or "linkedin"

@app.get("/health")
def health():
    return {"ok": True, "adapters": list(model.peft_config), "gpu": torch.cuda.get_device_name(0)}

@app.post("/elon")
def post_elon(body: ElonIn):
    if body.kind not in ("interview", "x"):
        raise HTTPException(422, "kind must be interview or x")
    if body.model not in ELON_MODELS:
        raise HTTPException(422, "model must be sft or base")
    return elon(body.question, body.kind, which=body.model)

@app.post("/lemkin")
def post_lemkin(body: LemkinIn):
    if body.medium not in LEMKIN_INSTR:
        raise HTTPException(422, "medium must be blog, x or linkedin")
    return lemkin(body.medium, body.title)

if "SERVER_THREAD" not in globals():
    SERVER_THREAD = threading.Thread(target=uvicorn.run, args=(app,), kwargs={"host": "0.0.0.0", "port": PORT, "log_level": "warning"}, daemon=True)
    SERVER_THREAD.start()
time.sleep(3)
print("local health:", urllib.request.urlopen(f"http://localhost:{PORT}/health").read().decode())

if not os.path.exists("/content/cloudflared"):
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "/content/cloudflared")
    os.chmod("/content/cloudflared", 0o755)
# The tunnel writes its log to a file: a pipe that nobody reads fills up and freezes the tunnel.
if "TUNNEL" in globals():
    TUNNEL.kill()
TUNNEL_LOG = open("/content/cloudflared.log", "w")
TUNNEL = subprocess.Popen(["/content/cloudflared", "tunnel", "--url", f"http://localhost:{PORT}", "--no-autoupdate"],
                          stdout=TUNNEL_LOG, stderr=subprocess.STDOUT)
PUBLIC_URL = None
for _ in range(90):
    time.sleep(1)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/cloudflared.log").read())
    if m:
        PUBLIC_URL = m.group(0)
        break
print("\n" + "=" * 70 + f"\nMODEL_SERVER_URL = {PUBLIC_URL}\n" + "=" * 70)
print("Put this link in the backend (see the UI README). Keep this tab open.")
''')

code("keep_alive", r'''
# Optional: test the public link from here, then keep the cell running so the session stays busy.
time.sleep(8)
try:
    print("public health:", urllib.request.urlopen(PUBLIC_URL + "/health", timeout=30).read().decode())
except Exception as e:
    print("public link not reachable yet (Cloudflare can take up to a minute):", e)
while True:
    time.sleep(60)
''')

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = HERE / "09_demo_model_server.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out)
