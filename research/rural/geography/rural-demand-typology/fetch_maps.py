from pathlib import Path
import json, requests, concurrent.futures

P = Path(__file__).resolve().parent
R = P / "raw"
a = json.loads((P / "analysis-summary.json").read_text())
jobs = []
for row in a["representatives"]:
    fips = row["FIPS"]
    jobs.append(
        (
            f"roads_{fips}.zip",
            f"https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_{fips}_roads.zip",
        )
    )
    state = fips[:2]
    jobs.append(
        (
            f"places_{state}.zip",
            f"https://www2.census.gov/geo/tiger/TIGER2025/PLACE/tl_2025_{state}_place.zip",
        )
    )
jobs.append(
    ("counties.zip", "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_500k.zip")
)


def fetch(job):
    name, url = job
    p = R / name
    if p.exists():
        return name, "cached"
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    assert r.content[:2] == b"PK"
    p.write_bytes(r.content)
    return name, len(r.content)


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for result in ex.map(fetch, list(dict.fromkeys(jobs))):
        print(result, flush=True)
(R / "map-sources.json").write_text(json.dumps(dict(jobs), indent=2))
