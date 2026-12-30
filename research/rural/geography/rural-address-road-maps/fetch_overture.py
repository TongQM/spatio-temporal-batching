import sys, json, time
from pathlib import Path
import duckdb

P = Path(__file__).resolve().parent
R = P / "raw"
release = json.loads((R / "overture-catalog.json").read_text())["latest"]
c = duckdb.connect(config={"extension_directory": str(R / "duckdb-extensions")})
c.execute(
    "LOAD httpfs; LOAD spatial; SET s3_region='us-west-2'; SET threads=6; SET memory_limit='2GB';"
)
rows = json.loads((R / "coverage-probe.json").read_text())
queries = []
for row in rows:
    if row["fips"] not in ["29139", "26151", "32009"]:
        continue
    f = row["fips"]
    p = R / f"overture_addresses_{f}.geojson"
    if p.exists():
        continue
    xmin, ymin, xmax, ymax = row["bbox"]
    u = f"s3://overturemaps-us-west-2/release/{release}/theme=addresses/type=address/*.parquet"
    sql = f"SELECT id, CAST(sources AS JSON) AS sources, geometry FROM read_parquet('{u}') WHERE bbox.xmin BETWEEN {xmin} AND {xmax} AND bbox.ymin BETWEEN {ymin} AND {ymax}"
    queries.append({"fips": f, "type": "addresses", "sql": sql})
    print("START addresses", f, flush=True)
    t = time.time()
    c.execute(f"COPY ({sql}) TO '{p}' WITH (FORMAT GDAL, DRIVER 'GeoJSON')")
    j = json.loads(p.read_text())
    print("DONE addresses", f, len(j["features"]), round(time.time() - t, 1), flush=True)
for row in rows:
    f = row["fips"]
    p = R / f"overture_buildings_{f}.geojson"
    if p.exists():
        continue
    xmin, ymin, xmax, ymax = row["bbox"]
    u = f"s3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*.parquet"
    sql = f"SELECT id, subtype, class, CAST(sources AS JSON) AS sources, geometry FROM read_parquet('{u}') WHERE bbox.xmin < {xmax} AND bbox.xmax > {xmin} AND bbox.ymin < {ymax} AND bbox.ymax > {ymin}"
    queries.append({"fips": f, "type": "buildings", "sql": sql})
    print("START buildings", f, flush=True)
    t = time.time()
    c.execute(f"COPY ({sql}) TO '{p}' WITH (FORMAT GDAL, DRIVER 'GeoJSON')")
    j = json.loads(p.read_text())
    print("DONE buildings", f, len(j["features"]), round(time.time() - t, 1), flush=True)
(R / "overture-queries.json").write_text(json.dumps(queries, indent=2))
