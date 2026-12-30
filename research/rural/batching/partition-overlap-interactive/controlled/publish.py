"""Self-contained HTML; no base64 payload, network dependency or unfilled template."""

from pathlib import Path
import json, hashlib

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "data.json").read_text())
    validation = ROOT / "validation.json"
    if validation.exists():
        data["validation"] = json.loads(validation.read_text())
    template = (ROOT / "dashboard.template.html").read_text()
    script = (ROOT / "dashboard.js").read_text()
    assert template.count("__DATA__") == template.count("__SCRIPT__") == 1
    text = template.replace(
        "__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    ).replace("__SCRIPT__", script)
    assert "__DATA__" not in text and "__SCRIPT__" not in text and "__PACKED__" not in text
    (ROOT / "index.html").write_text(text)
    print(
        json.dumps(
            {"bytes": len(text.encode()), "sha256": hashlib.sha256(text.encode()).hexdigest()}
        )
    )


if __name__ == "__main__":
    main()
