import sys, json, time, concurrent.futures
from pathlib import Path
import duckdb

P = Path(__file__).resolve().parent
R = P / "raw"
rows = json.loads((R / "coverage-probe.json").read_text())


def overlaps(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def fetch(job):
    theme, row = job
    f = row["fips"]
    dest = R / f"overture_{theme}_{f}.geojson"
    temp = dest.with_suffix(".partial.geojson")
    if dest.exists():
        try:
            j = json.loads(dest.read_text())
            return theme, f, len(j["features"]), "cached"
        except json.JSONDecodeError:
            pass
    idx = json.loads((R / f"{theme}-file-index.json").read_text())
    items = [x for x in idx if overlaps(x["bbox"], row["bbox"])]
    urls = [x["assets"]["azure"]["href"] for x in items]
    c = duckdb.connect(config={"extension_directory": str(R / "duckdb-extensions")})
    c.execute(
        "LOAD httpfs; LOAD spatial; SET threads=4; SET memory_limit='1GB'; SET http_timeout=45; SET http_retries=1;"
    )
    xmin, ymin, xmax, ymax = row["bbox"]
    projection = (
        "id, CAST(sources AS JSON) AS sources, geometry"
        if theme == "addresses"
        else "id, subtype, class, CAST(sources AS JSON) AS sources, geometry"
    )
    sql = f"SELECT {projection} FROM read_parquet({repr(urls)}) WHERE bbox.xmin < {xmax} AND bbox.xmax > {xmin} AND bbox.ymin < {ymax} AND bbox.ymax > {ymin}"
    (R / f"query_{theme}_{f}.sql").write_text(sql)
    print("START", theme, f, len(urls), flush=True)
    t = time.time()
    c.execute(f"COPY ({sql}) TO '{temp}' WITH (FORMAT GDAL, DRIVER 'GeoJSON')")
    j = json.loads(temp.read_text())
    temp.replace(dest)
    c.close()
    return theme, f, len(j["features"]), round(time.time() - t, 1)


jobs = [("addresses", r) for r in rows if r["fips"] in ["29139", "26151", "32009"]] + [
    ("buildings", r) for r in rows
]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    fs = [ex.submit(fetch, j) for j in jobs]
    for f in concurrent.futures.as_completed(fs):
        try:
            print("DONE", f.result(), flush=True)
        except Exception as e:
            print("ERROR", repr(e), flush=True)
