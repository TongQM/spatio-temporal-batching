"""Public OSM geometry with shared-node IDs. No request locations are sent."""

import requests, json, gzip, sys, time
from pathlib import Path
from math import cos, radians

R = Path(__file__).resolve().parent
raw = R / "raw"
rows = json.loads((R.parent / "rural-address-road-maps/raw/coverage-probe.json").read_text())
api = (
    "https://overpass.private.coffee/api/interpreter"
    if "--mirror" in sys.argv
    else "https://overpass-api.de/api/interpreter"
)
highways = "motorway|trunk|primary|secondary|tertiary|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|residential|unclassified|living_street|road"
for r in rows:
    f = r["fips"]
    if len(sys.argv) > 1 and f not in sys.argv[1:]:
        continue
    file = raw / f"{f}.json.gz"
    if file.exists():
        continue
    west, south, east, north = r["bbox"]
    pad = 42 if f == "32009" else 16
    dy = pad / 111
    dx = dy / cos(radians(0.5 * (south + north)))
    bb = f"{south - dy:.5f},{west - dx:.5f},{north + dy:.5f},{east + dx:.5f}"
    if f == "32009":
        bb = "36.9200,-118.5300,38.5500,-116.8400"
    query = f'[out:json][timeout:160];way["highway"~"^({highways})$"]({bb});out body geom;'
    (raw / f"{f}.query.txt").write_text(query)
    print("Routing region", f, bb, flush=True)
    for i in range(2):
        try:
            t = time.time()
            res = requests.post(
                api,
                data={"data": query},
                timeout=(10, 190),
                headers={
                    "User-Agent": "Rural-batching-research/1.0 (county road network analysis)"
                },
            )
            print(f, res.status_code, len(res.content), res.text[:95], flush=True)
            res.raise_for_status()
            j = res.json()
            if "remark" in j or len(j.get("elements", [])) == 0:
                raise ValueError(j.get("remark", "empty"))
            print("OK", len(j["elements"]), round(time.time() - t, 1), flush=True)
            file.write_bytes(gzip.compress(res.content, compresslevel=4))
            (raw / f"{f}.endpoint.txt").write_text(api)
            break
        except Exception as e:
            print("Error", str(e)[:200], flush=True)
            if not i:
                time.sleep(10)
    time.sleep(2)
