import requests, json, concurrent.futures, geopandas as gpd
from pathlib import Path

P = Path(__file__).resolve().parent
c = gpd.read_file(P.parent / "rural-demand-typology/raw/counties.zip").to_crs(4326)
url = "https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/Address_Points_from_National_Address_Database_view/FeatureServer/0"
reps = [
    ("40153", "OK", "Woodward"),
    ("29139", "MO", "Montgomery"),
    ("26151", "MI", "Sanilac"),
    ("41057", "OR", "Tillamook"),
    ("32009", "NV", "Esmeralda"),
]


def count(row):
    f, st, name = row
    b = c[c.GEOID == f].total_bounds.tolist()
    p = {
        "f": "json",
        "where": f"State='{st}'",
        "geometry": ",".join(map(str, b)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "returnCountOnly": "true",
    }
    r = requests.get(url + "/query", params=p, timeout=60)
    r.raise_for_status()
    j = r.json()
    return {"fips": f, "state": st, "name": name, "bbox": b, **j}


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    r = list(ex.map(count, reps))
(P / "raw/coverage-probe.json").write_text(json.dumps(r, indent=2))
print(json.dumps(r, indent=2))
