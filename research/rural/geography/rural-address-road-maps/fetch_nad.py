from pathlib import Path
import json, requests, concurrent.futures, geopandas as gpd

P = Path(__file__).resolve().parent
R = P / "raw"
URL = "https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/Address_Points_from_National_Address_Database_view/FeatureServer/0"
rows = json.loads((R / "coverage-probe.json").read_text())


def fetch(row):
    f = row["fips"]
    path = R / f"nad_{f}.json"
    if row["count"] < 100:
        return f, "no adequate NAD coverage"
    if path.exists():
        return f, "cached"
    params = {
        "f": "json",
        "where": f"State='{row['state']}'",
        "geometry": ",".join(map(str, row["bbox"])),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outSR": 4326,
        "returnGeometry": "true",
        "outFields": "OBJECTID,County,Placement,AddrClass,Addr_Type,NAD_Source,DateUpdate",
        "orderByFields": "OBJECTID",
        "resultRecordCount": 2000,
    }
    feats = []
    for offset in range(0, row["count"], 2000):
        j = requests.get(
            URL + "/query", params=dict(params, resultOffset=offset), timeout=90
        ).json()
        assert "error" not in j, j
        feats.extend(j["features"])
    assert len(feats) == row["count"]
    assert len({x["attributes"]["OBJECTID"] for x in feats}) == len(feats)
    path.write_text(json.dumps({"source": URL, "count_bbox": row["count"], "features": feats}))
    return f, len(feats)


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    for x in ex.map(fetch, rows):
        print(x, flush=True)
