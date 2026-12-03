"""Stand-in for the Colab model server, for local UI checks only. Same API as 09_demo_model_server.ipynb; every
reply is labelled FAKE so it can never be mistaken for model output.

    python fake_model_server.py   (port 8001)
"""
import time

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class ElonIn(BaseModel):
    question: str
    kind: str = "interview"
    model: str = "sft"


class LemkinIn(BaseModel):
    title: str
    medium: str = "x"


@app.get("/health")
def health():
    return {"ok": True, "adapters": ["elon", "lemkin"], "gpu": "FAKE (local check)"}


@app.post("/elon")
def elon(body: ElonIn):
    time.sleep(1)
    return {"answer": f"[FAKE local check] {body.model} answer to: {body.question}", "model": f"FAKE server ({body.model})", "which": body.model,
            "prompt": f"Answer this interview question in the style of Elon Musk: {body.question}", "seconds": 1.0}


@app.post("/lemkin")
def lemkin(body: LemkinIn):
    time.sleep(1)
    return {"draft": f"[FAKE local check] Lemkin pass 2 {body.medium} draft about {body.title}.",
            "model": "FAKE server (Lemkin pass 2 path)", "prompt": f"{body.medium}: {body.title}", "seconds": 1.0}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="warning")
