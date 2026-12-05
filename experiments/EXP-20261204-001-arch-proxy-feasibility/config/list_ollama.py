"""List local Ollama models needed for retrieval. Does not load a GPU model."""
from __future__ import annotations

import json
import urllib.request

def main() -> None:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
        payload = json.load(response)
    for model in payload.get("models", []):
        print(model.get("name"), model.get("details", {}).get("parameter_size"), model.get("details", {}).get("family"))

if __name__ == "__main__":
    main()
