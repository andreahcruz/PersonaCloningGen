"""Drive the Streamlit script the way the testing API does, including one real generation.

The browser session showed the controls. This run commits the widget values inside
the Streamlit runtime, which the browser automation could not do.
"""
from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "raw" / "streamlit_apptest.json"
TOPIC = "A renewal clause belongs in the first enterprise contract"


def main() -> None:
    app = AppTest.from_file(str(ROOT / "user_interface.py"), default_timeout=240)
    app.run()
    backend = app.sidebar.selectbox[0].value
    format_name = app.sidebar.selectbox[1].value
    budget = app.sidebar.selectbox[3].value if len(app.sidebar.selectbox) > 3 else None
    app.sidebar.text_input[0].set_value(TOPIC).run()
    button = next(item for item in app.sidebar.button if item.label == "Generate")
    button.click().run()
    record = {
        "backend": backend,
        "format": format_name,
        "budget": budget,
        "topic": TOPIC,
        "exception": None if app.exception is None else str(app.exception),
        "errors": [item.value for item in app.error],
        "success": [item.value for item in app.success],
        "captions": [item.value for item in app.caption],
        "markdown_lengths": [len(item.value) for item in app.markdown],
        "markdown": [item.value for item in app.markdown],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: record[key] for key in record if key != "markdown"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
