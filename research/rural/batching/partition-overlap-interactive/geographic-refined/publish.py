"""Build every user-facing entry point; never expose an unfilled template as HTML."""

from pathlib import Path
import base64
import gzip
import json
import re

ROOT = Path(__file__).resolve().parent


def main():
    corrected = ROOT.parent / "controlled" / "publish.py"
    if corrected.exists() and (corrected.parent / "data.json").exists():
        import runpy

        runpy.run_path(str(corrected), run_name="__main__")
        print(
            "Published the corrected controlled experiments; historical clipped data were retained."
        )
        return
    data = json.loads((ROOT / "data.json").read_text())
    decomposition = json.loads((ROOT / "decomposition.json").read_text())
    keys = [
        "widths",
        "distances",
        "rates",
        "capacity",
        "tour",
        "queue",
        "benefit",
        "benefit_ci",
        "incremental",
        "incremental_ci",
        "depot",
    ]
    payload = {k: data[k] for k in keys}
    payload["critical"] = json.loads((ROOT / "critical.json").read_text())
    payload.update({k: decomposition[k] for k in ["ride_extra", "ride_extra_ci", "queue_extra_ci"]})

    def compact(x):
        if isinstance(x, list):
            return [compact(y) for y in x]
        return round(x, 3) if isinstance(x, float) else x

    payload["queue_extra_ci"] = compact(payload["queue_extra_ci"])
    packed = base64.b64encode(
        gzip.compress(json.dumps(payload, separators=(",", ":")).encode())
    ).decode()
    template = (ROOT / "fragment.template.html.in").read_text()
    assert template.count("__PACKED__") == 1
    fragment = template.replace("__PACKED__", packed)
    assert len(fragment.encode()) < 1_000_000
    assert json.loads(gzip.decompress(base64.b64decode(packed))) == payload
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Geographic batching</title><body>'
        + fragment
        + "</body></html>"
    )
    (ROOT / "index.html").write_text(page)
    print("Published the historical geographic dashboard.")


if __name__ == "__main__":
    main()
