from pathlib import Path
import requests, pandas as pd, json, concurrent.futures, time

P = Path(__file__).resolve().parent
R = P / "raw"
URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Census2020/MapServer/10"
)


def get(u, params=None):
    for attempt in range(3):
        try:
            r = requests.get(u, params=params, timeout=90)
            r.raise_for_status()
            return r
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


rucc = R / "rucc2023.csv"
if not rucc.exists():
    rucc.write_bytes(
        get("https://www.ers.usda.gov/media/5768/2023-rural-urban-continuum-codes.csv").content
    )
d = pd.read_csv(rucc, encoding="latin1", dtype=str)
d.columns = d.columns.str.strip()
w = d.pivot(
    index=["FIPS", "State", "County_Name"], columns="Attribute", values="Value"
).reset_index()
w["FIPS"] = w.FIPS.str.zfill(5)
w["RUCC_2023"] = pd.to_numeric(w.RUCC_2023, errors="coerce")
w["Population_2020"] = pd.to_numeric(w.Population_2020, errors="coerce")
regions = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IN IL MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY CA OR WA",
}
lookup = {s: r for r, ss in regions.items() for s in ss.split()}
w["region"] = w.State.map(lookup)
elig = w[w.region.notna() & w.RUCC_2023.between(6, 9)].sort_values("FIPS")
parts = []
for (region, code), g in elig.groupby(["region", "RUCC_2023"]):
    parts.append(g.sample(n=min(3, len(g)), random_state=20261202))
sample = pd.concat(parts)
anchors = w[w.FIPS.isin(["19151", "50027"])].copy()
anchors["region"] = anchors.State.map(lookup)
sample = (
    pd.concat([sample, anchors]).drop_duplicates("FIPS").sort_values("FIPS").reset_index(drop=True)
)
sample["selection"] = sample.FIPS.apply(
    lambda f: "context anchor" if f in ["19151", "50027"] else "stratified random"
)
sample.to_csv(P / "sample.csv", index=False)
print("SAMPLE", len(sample), sample.groupby("region").size().to_dict(), flush=True)


def fetch(row):
    fips = row["FIPS"]
    p = R / (fips + "_blocks.json")
    if p.exists():
        return fips, "cached"
    where = f"STATE='{fips[:2]}' AND COUNTY='{fips[2:]}' AND POP100>0"
    base = {"f": "json", "where": where, "returnGeometry": "false"}
    count = get(URL + "/query", dict(base, returnCountOnly="true")).json()
    j = get(
        URL + "/query",
        dict(
            base,
            outFields="GEOID,POP100,HU100,INTPTLAT,INTPTLON,AREALAND,UR",
            resultRecordCount=100000,
            orderByFields="GEOID",
        ),
    ).json()
    assert "error" not in j, j
    assert not j.get("exceededTransferLimit", False), fips
    assert len(j["features"]) == count["count"], (fips, count, len(j["features"]))
    attrs = [x["attributes"] for x in j["features"]]
    assert len({x["GEOID"] for x in attrs}) == len(attrs)
    total = sum(x["POP100"] for x in attrs)
    assert total == row["Population_2020"], (fips, total, row["Population_2020"])
    p.write_text(
        json.dumps(
            {
                "url": URL + "/query",
                "where": where,
                "retrieved": "2026-12-02",
                "count": len(attrs),
                "population": total,
                "records": attrs,
            }
        )
    )
    return fips, len(attrs), int(total)


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    fs = [ex.submit(fetch, row) for row in sample.to_dict("records")]
    for f in concurrent.futures.as_completed(fs):
        print(f.result(), flush=True)
meta = get(URL, {"f": "json"}).json()
(R / "block-layer-metadata.json").write_text(json.dumps(meta))
print("DONE", flush=True)
