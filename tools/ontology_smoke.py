"""Small JSON HTTP client for local ontology runtime checks."""
from __future__ import annotations

import json
from urllib.request import Request, urlopen


def call(base: str, path: str, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(base.rstrip("/") + path, data=body,
                      headers={"Content-Type": "application/json"} if body is not None else {},
                      method="POST" if body is not None else "GET")
    with urlopen(request, timeout=620) as response:
        return json.loads(response.read())
