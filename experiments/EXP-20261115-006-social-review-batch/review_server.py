"""Local review server. Binds to 127.0.0.1 only."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANDIDATES = ROOT / "review_candidates.json"
DECISIONS = ROOT / "human_decisions.jsonl"
PAGE = ROOT / "review.html"
HOST = "127.0.0.1"
PORT = 8765


def read_decisions() -> list[dict]:
    if not DECISIONS.exists():
        return []
    rows = []
    for line in DECISIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    latest = {}
    for row in rows:
        latest[row["review_id"]] = row
    return list(latest.values())


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/review.html"}:
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if self.path == "/candidates":
            self._send(200, CANDIDATES.read_bytes(), "application/json; charset=utf-8")
            return
        if self.path == "/decisions":
            payload = json.dumps(read_decisions()).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/decision":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        required = {"review_id", "source_document_id", "group_id", "decision"}
        if not required <= set(payload):
            self._send(400, b"missing fields", "text/plain; charset=utf-8")
            return
        with DECISIONS.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._send(204, b"", "text/plain; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:
        return


if __name__ == "__main__":
    if not CANDIDATES.exists():
        raise SystemExit("review_candidates.json is not ready")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"http://{HOST}:{PORT}", flush=True)
    server.serve_forever()
