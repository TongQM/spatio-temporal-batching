"""Bounded extracts of public Allegheny County address and building geometry."""

import concurrent.futures
import json
from pathlib import Path
import time

import geopandas as gpd
import requests

P = Path(__file__).resolve().parent
R = P / "raw"
R.mkdir(exist_ok=True)
BASE = "https://mapservices.pasda.psu.edu/server/rest/services/pasda/AlleghenyCounty/MapServer"
BBOX = [-79.91, 40.305, -79.69, 40.475]


def get(url, params):
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            result = response.json()
            if "error" in result:
                raise RuntimeError(result["error"])
            return result
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1)


def extract(name, layer, fields):
    destination = R / (name + ".geojson")
    if destination.exists():
        print(name, "cached", flush=True)
        return
    url = f"{BASE}/{layer}"
    metadata = get(url, {"f": "json"})
    (R / (name + "-metadata.json")).write_text(json.dumps(metadata, indent=2))
    query = {
        "where": "1=1",
        "geometry": ",".join(map(str, BBOX)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
    }
    count = get(url + "/query", {**query, "returnCountOnly": "true", "f": "json"})["count"]
    ids = get(url + "/query", {**query, "returnIdsOnly": "true", "f": "json"})["objectIds"]
    assert len(ids) == len(set(ids)) == count
    ids.sort()
    (R / (name + "-query.json")).write_text(
        json.dumps(
            {
                "url": url,
                "query": query,
                "outFields": fields,
                "expected_count": count,
                "layer_name": metadata["name"],
            },
            indent=2,
        )
    )
    print(name, metadata["name"], count, "features", flush=True)
    # This endpoint caps GeoJSON responses at 1000, despite the alternate
    # service hostname advertising a larger maxRecordCount.
    chunks = list(range(0, count, 1000))

    def chunk_read(offset):
        cache = R / f"{name}-page-{offset:06d}.json"
        if cache.exists():
            data = json.loads(cache.read_text())
        else:
            data = get(
                url + "/query",
                {
                    **query,
                    "resultOffset": offset,
                    "resultRecordCount": 1000,
                    "orderByFields": "OBJECTID ASC",
                    "outFields": fields,
                    "returnGeometry": "true",
                    "outSR": 4326,
                    "f": "geojson",
                },
            )
            cache.write_text(json.dumps(data))
        assert len(data["features"]) == min(1000, count - offset)
        return data["features"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        features = [feature for batch in pool.map(chunk_read, chunks) for feature in batch]
    returned_ids = [f["properties"]["OBJECTID"] for f in features]
    assert set(returned_ids) == set(ids)
    destination.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    print(name, "saved", len(features), flush=True)


if __name__ == "__main__":
    extract("addresses", 32, "OBJECTID,ADDRESS_ID,ADDRESS_TY,STATUS,MUNICIPALI,SOURCE")
    extract("buildings", 11, "OBJECTID")
