from pathlib import Path
import requests, json, concurrent.futures, time

P = Path(__file__).resolve().parent
R = P / "raw"
rows = json.loads((R / "coverage-probe.json").read_text())


def overlaps(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def get(link):
    r = requests.get(link["href"], timeout=45)
    r.raise_for_status()
    return r.json()


for theme in ["addresses", "buildings"]:
    p = R / f"{theme}-file-index.json"
    if p.exists():
        items = json.loads(p.read_text())
    else:
        j = json.loads((R / f"{theme}-collection.json").read_text())
        links = [x for x in j["links"] if x["rel"] == "item"]
        print("INDEX", theme, len(links), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            items = list(ex.map(get, links))
        p.write_text(json.dumps(items))
    for row in rows:
        selected = [x for x in items if overlaps(x["bbox"], row["bbox"])]
        print(theme, row["fips"], "files", len(selected), [x["id"] for x in selected], flush=True)
print("INDEX DONE", flush=True)
