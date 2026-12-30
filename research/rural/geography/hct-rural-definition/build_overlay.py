"""Overlay the project HCT route archive on the corrected 2020 Census UA.

All containment calculations use full-resolution source geometry. Display
simplification is applied only to the plotted urban boundary and basemap.
"""

from pathlib import Path
import json
import hashlib
import warnings

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.patheffects as pe
import polyline
from pyproj import Transformer
from shapely.geometry import Point, LineString, box, mapping, shape
from shapely.ops import transform, unary_union

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[3]
ROUTE_FILE = WORKSPACE / "data/hct_routes.json"
CRS = 26917  # NAD83 / UTM zone 17N, metres
forward = Transformer.from_crs(4326, CRS, always_xy=True).transform
inverse = Transformer.from_crs(CRS, 4326, always_xy=True).transform

source = json.loads(ROUTE_FILE.read_text())
ua_json = json.loads((ROOT / "pittsburgh-ua-2020.geojson").read_text())
ua = transform(forward, shape(ua_json["features"][0]["geometry"]))
assert ua.is_valid
COLORS = {"East Pittsburgh": "#078761", "Monroeville": "#a126bd", "McKeesport": "#1262c7"}
routes = []
records = []
stop_features = []
route_features = []
outside_features = []
for route in source:
    coords = [(lon, lat) for lat, lon in polyline.decode(route["EncodedPolyline"])]
    raw_line = LineString(coords)
    line = transform(forward, raw_line)
    outside = line.difference(ua)
    # Set intersections can dissolve repeated traversals. Account for length
    # segment by segment when needed, retaining the supplied route sequence.
    fully_covered = bool(ua.covers(line))
    outside_length = (
        0.0
        if fully_covered
        else sum(
            LineString([a, b]).difference(ua).length
            for a, b in zip(list(line.coords)[:-1], list(line.coords)[1:])
        )
    )
    inside_length = line.length - outside_length
    assert 0 <= outside_length <= line.length + 0.001
    assert fully_covered == outside.is_empty
    stop_count = len(route["Stops"])
    outside_stops = []
    for stop in route["Stops"]:
        point = Point(stop["Longitude"], stop["Latitude"])
        is_inside = ua.covers(transform(forward, point))
        if not is_inside:
            outside_stops.append(stop["Description"])
        stop_features.append(
            {
                "type": "Feature",
                "properties": {
                    "route": route["Description"],
                    "stop": stop["Description"],
                    "inside_2020_ua": is_inside,
                },
                "geometry": mapping(point),
            }
        )
    record = {
        "route": route["Description"],
        "vertices": len(coords),
        "polyline_length_m": line.length,
        "outside_length_m": outside_length,
        "inside_length_percent": round(100 * inside_length / line.length, 10),
        "stop_records": stop_count,
        "inside_stop_records": stop_count - len(outside_stops),
        "outside_stop_names": outside_stops,
        "fully_covered": fully_covered,
    }
    records.append(record)
    routes.append((route["Description"], line, route))
    route_features.append({"type": "Feature", "properties": record, "geometry": mapping(raw_line)})
    if not outside.is_empty:
        outside_features.append(
            {
                "type": "Feature",
                "properties": {"route": route["Description"]},
                "geometry": mapping(transform(inverse, outside)),
            }
        )

for filename, features in [
    ("hct-study-routes.geojson", route_features),
    ("hct-study-stops.geojson", stop_features),
    ("outside-ua-route-segments.geojson", outside_features),
]:
    (ROOT / filename).write_text(json.dumps({"type": "FeatureCollection", "features": features}))

metrics = {
    "checked_date": "2026-12-03",
    "urban_area": ua_json["features"][0]["properties"],
    "analysis_crs": f"EPSG:{CRS}",
    "routes_source": str(ROUTE_FILE),
    "routes_sha256": hashlib.sha256(ROUTE_FILE.read_bytes()).hexdigest(),
    "routes_vintage": "Project archive; service-effective date not specified in the source file",
    "method": "Decode encoded route polylines; intersect full-resolution lines and stop coordinates with the full-resolution corrected 2020 Census UA. No buffer is used for classification. Repeated route traversals are retained in length accounting.",
    "routes": records,
    "unique_stop_coordinates": len(
        {(s["geometry"]["coordinates"][0], s["geometry"]["coordinates"][1]) for s in stop_features}
    ),
    "limits": "Classifies supplied route geometry and stop coordinates, not the entire service catchment, rider origins, municipalities, or live 2026 operations.",
}
(ROOT / "spatial-check.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))

# Detailed eastern-Pittsburgh map, with a regional inset showing the UA extent.
all_lines = unary_union([line for _, line, _ in routes])
x0, y0, x1, y1 = all_lines.bounds
main_bounds = (x0 - 2600, y0 - 4000, x1 + 4000, y1 + 2000)
main_box = box(*main_bounds)
basemap = {}
for name in [
    "primary-roads",
    "secondary-roads",
    "local-roads",
    "water",
    "allegheny-municipalities-2020",
]:
    frame = gpd.read_file(ROOT / f"{name}.geojson").to_crs(CRS)
    frame = frame[frame.intersects(main_box)].copy()
    frame.geometry = frame.geometry.intersection(main_box)
    basemap[name] = frame

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titleweight": "medium",
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(figsize=(12, 11), facecolor="white")
ax = fig.add_axes([0.045, 0.115, 0.91, 0.78])
ax.set_facecolor("#faf5e9")
ua_display = ua.intersection(main_box).simplify(2, preserve_topology=True)
gpd.GeoSeries([ua_display], crs=CRS).plot(
    ax=ax, facecolor="#e1e9ee", edgecolor="#6f8d9b", linewidth=0.8, zorder=1
)
basemap["local-roads"].plot(ax=ax, color="#c7cdd0", linewidth=0.28, alpha=0.8, zorder=2)
basemap["secondary-roads"].plot(ax=ax, color="#b0b8bd", linewidth=0.65, zorder=3)
basemap["primary-roads"].plot(ax=ax, color="#a7b1b8", linewidth=1.1, zorder=3)
basemap["allegheny-municipalities-2020"].boundary.plot(
    ax=ax, color="#a0aab0", linewidth=0.5, linestyle=(0, (3, 3)), alpha=0.6, zorder=3
)
basemap["water"].plot(ax=ax, color="#afd5e6", edgecolor="none", zorder=4)
for name, line, route in routes:
    gpd.GeoSeries([line], crs=CRS).plot(ax=ax, color="white", linewidth=4.1, zorder=6)
    gpd.GeoSeries([line], crs=CRS).plot(ax=ax, color=COLORS[name], linewidth=2.4, zorder=7)
    points = [forward(s["Longitude"], s["Latitude"]) for s in route["Stops"]]
    ax.scatter(
        [p[0] for p in points],
        [p[1] for p in points],
        s=8,
        c=COLORS[name],
        edgecolors="white",
        linewidths=0.35,
        zorder=8,
    )

muni = gpd.read_file(ROOT / "allegheny-municipalities-2020.geojson")
label_offsets = {
    "Swissvale": (-450, 400),
    "Braddock": (-850, -420),
    "Turtle Creek": (650, 100),
    "Monroeville": (400, 650),
    "McKeesport": (-1200, -180),
    "White Oak": (600, -350),
    "Liberty": (-300, -450),
    "Pitcairn": (700, -150),
}
for name, (dx, dy) in label_offsets.items():
    match = muni[muni.BASENAME == name]
    if match.empty:
        continue
    row = match.iloc[0]
    px, py = forward(float(row.INTPTLON), float(row.INTPTLAT))
    ax.text(
        px + dx,
        py + dy,
        name,
        fontsize=11,
        color="#27343c",
        ha="center",
        zorder=10,
        path_effects=[pe.withStroke(linewidth=3.5, foreground="white", alpha=0.9)],
    )

hub_stop = next(s for r in source for s in r["Stops"] if "Walmart" in s["Description"])
hx, hy = forward(hub_stop["Longitude"], hub_stop["Latitude"])
ax.scatter(
    [hx], [hy], s=180, marker="*", c="#f3bf45", edgecolors="#27343c", linewidths=0.9, zorder=12
)
ax.annotate(
    "Walmart transfer hub",
    (hx, hy),
    xytext=(hx - 4500, hy + 800),
    color="#24343e",
    fontsize=10.5,
    arrowprops={"arrowstyle": "-", "color": "#586e7a", "lw": 0.9},
    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.93},
    zorder=11,
)

ax.set_xlim(main_bounds[0], main_bounds[2])
ax.set_ylim(main_bounds[1], main_bounds[3])
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_color("#d2d9dd")

handles = [
    Patch(facecolor="#e1e9ee", edgecolor="#6f8d9b", label="2020 Pittsburgh Urban Area"),
    Patch(facecolor="#faf5e9", edgecolor="#d6cbb6", label="Outside Pittsburgh UA"),
    *[Line2D([0], [0], color=COLORS[n], lw=2.7, label=n) for n, _, _ in routes],
]
legend = ax.legend(
    handles=handles,
    loc="lower left",
    frameon=True,
    framealpha=0.96,
    facecolor="white",
    edgecolor="#d7dfe4",
    fontsize=10,
    labelspacing=0.6,
    borderpad=0.8,
    handlelength=2.2,
)
legend.set_zorder(20)

# Scale in projected metres and north arrow.
sx, sy = main_bounds[2] - 4200, main_bounds[1] + 650
ax.plot([sx, sx + 2000], [sy, sy], color="#25363e", lw=2.2, zorder=15)
for tick, label in [(0, "0"), (1000, "1"), (2000, "2 km")]:
    ax.plot([sx + tick, sx + tick], [sy - 90, sy + 90], color="#25363e", lw=1.2, zorder=15)
    ax.text(sx + tick, sy + 170, label, ha="center", fontsize=9, color="#25363e", zorder=15)
nx, ny = main_bounds[0] + 750, main_bounds[3] - 1200
ax.annotate(
    "N",
    xy=(nx, ny),
    xytext=(nx, ny - 750),
    ha="center",
    va="center",
    fontsize=11,
    arrowprops={"arrowstyle": "-|>", "color": "#25363e", "lw": 1.3},
    zorder=15,
)

# The inset is geographic context, not the classification calculation.
inset = ax.inset_axes([0.80, 0.80, 0.185, 0.18], zorder=25)
inset.set_facecolor("#faf5e9")
gpd.GeoSeries([ua.simplify(60, preserve_topology=True)], crs=CRS).plot(
    ax=inset, facecolor="#d5e2e9", edgecolor="#7594a5", linewidth=0.3
)
inset.add_patch(
    Rectangle(
        (main_bounds[0], main_bounds[1]),
        main_bounds[2] - main_bounds[0],
        main_bounds[3] - main_bounds[1],
        fill=False,
        ec="#263e50",
        lw=1.3,
    )
)
inset.set_xticks([])
inset.set_yticks([])
inset.set_title("Pittsburgh UA", fontsize=8.5, pad=5)
for s in inset.spines.values():
    s.set_color("#c6d2d9")

fig.text(
    0.055,
    0.961,
    "HCT routes within the 2020 Pittsburgh Urban Area",
    fontsize=20,
    weight="medium",
    color="#183241",
)
fig.text(
    0.055,
    0.929,
    "Full route geometry checked: all 3 archived routes and all 156 stop records are inside the UA.",
    fontsize=11.5,
    color="#435864",
)
fig.text(
    0.055,
    0.067,
    "Boundary: U.S. Census Bureau, corrected 2020 urban areas (Pittsburgh UA 69697).",
    fontsize=9.3,
    color="#4d606b",
)
fig.text(
    0.055,
    0.047,
    "Routes: HCT project archive; effective service date unspecified. Roads and water: Census TIGERweb. Checked 3 Dec 2026.",
    fontsize=9.3,
    color="#4d606b",
)
fig.text(
    0.055,
    0.027,
    "This checks the supplied routes and stops, not the full service catchment or current live operations. No boundary buffer was used.",
    fontsize=9.1,
    color="#4d606b",
)
for ext in ["png", "pdf"]:
    fig.savefig(ROOT / f"hct-routes-census-2020-ua.{ext}", dpi=220, facecolor="white")
plt.close(fig)

# Store sufficient source detail to reproduce the figure and distinguish vintages.
(ROOT / "sources-and-methods.md").write_text("""# HCT routes and the 2020 Pittsburgh urban area

Checked: 2026-12-03. This is an overlay of the project route archive, not a claim about live 2026 service.

## Sources

- Census corrected 2020 urban area, queried by UA = 69697, full geometry: https://tigerweb.geo.census.gov/arcgis/rest/services/Census2020/Urban/MapServer/0
- 2020 municipal boundaries: https://tigerweb.geo.census.gov/arcgis/rest/services/Census2020/Places_CouSub_ConCity_SubMCD/MapServer/1
- Road context: https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer (layers 2, 6, 8).
- Water context: https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Hydro/MapServer/1
- Route geometry and stop coordinates: spatio-temporal-batching/data/hct_routes.json in this workspace. The source contains encoded polylines and stop records for East Pittsburgh, Monroeville, and McKeesport. No effective service date is stored in the file. The official public route map was inspected for broad route correspondence, but no equality with current routes is claimed: https://heritageserves.org/how-we-serve/transportation/

## Method

Decode the route polylines at standard 1e-5 degree precision. Project routes, stops and the full-resolution urban-area polygon to NAD83 / UTM zone 17N (EPSG:26917). Compute route intersection and difference against the polygon and point coverage for every stop record. Use no buffer. Display simplification does not affect any containment results. Repeated traversals in the supplied polylines are retained; lengths should not be treated as a deduplicated road-network extent. Stop records are counted per route and contain repeated shared or direction-specific locations.

All three route polylines are fully covered by the urban-area polygon. All 156 route-stop records are inside (133 distinct coordinate pairs). This does not classify every parcel within a municipality, every rider origin, an assumed service-region polygon, or routes modified after the source archive.

The map labels areas outside the Pittsburgh UA as such, without asserting that no other urban area could exist anywhere outside the displayed UA.
""")
