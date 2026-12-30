import sys, requests, json
from pathlib import Path
import duckdb

P = Path(__file__).resolve().parent
j = requests.get("https://stac.overturemaps.org/catalog.json", timeout=40).json()
(P / "raw/overture-catalog.json").write_text(json.dumps(j))
print("LATEST", j.get("latest"), flush=True)
c = duckdb.connect(config={"extension_directory": str(P / "raw/duckdb-extensions")})
c.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
c.execute("SET s3_region='us-west-2'; SET threads=4;")
latest = j["latest"]
u = f"s3://overturemaps-us-west-2/release/{latest}/theme=addresses/type=address/*.parquet"
print(c.execute(f"DESCRIBE SELECT * FROM read_parquet('{u}')").fetchall(), flush=True)
