import json, pathlib, shutil
import geopandas as g, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shapely.geometry import Point, box

O = pathlib.Path(__file__).resolve().parent
P = O / "raw"
r = g.read_file(P / "ia_roads.zip").to_crs(26915)
pl = g.read_file(P / "ia_places.zip").to_crs(26915)
j = json.loads((P / "addresses-esri.json").read_text())
j = [f for f in j if f["attributes"]["County"] == "Pocahontas"]
a = g.GeoDataFrame(
    {"source_id": [f["attributes"]["OBJECTID"] for f in j]},
    geometry=[Point(f["geometry"]["x"], f["geometry"]["y"]) for f in j],
    crs=4326,
).to_crs(26915)
assert len(a) == 4894 and a.source_id.nunique() == 4894
bb = r.total_bounds
pl = pl[pl.intersects(box(*bb))]
mask = a.geometry.intersects(pl.geometry.unary_union)
print(
    "addresses",
    len(a),
    "inside place",
    int(mask.sum()),
    "outside",
    int((~mask).sum()),
    "unique locations",
    len(a.drop_duplicates("geometry")),
)
a.to_crs(4326).to_file(O / "address-points.geojson", driver="GeoJSON")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(11, 11.4))
bg = "#faf9f5"
ink = "#213a43"
red = "#c7442f"
teal = "#417f88"
ax.set_facecolor(bg)
pl.boundary.plot(ax=ax, color="#cbb7a4", linewidth=0.65, zorder=1)
r[r.MTFCC.isin(["S1400", "S1630"])].plot(ax=ax, color="#b1bfc0", linewidth=0.6, zorder=2)
r[r.MTFCC.isin(["S1100", "S1200"])].plot(ax=ax, color=teal, linewidth=1.4, zorder=3)
a.plot(ax=ax, color=red, markersize=5, alpha=0.78, zorder=4, linewidth=0)
for _, q in pl.iterrows():
    if q.NAME in [
        "Pocahontas",
        "Rolfe",
        "Havelock",
        "Plover",
        "Fonda",
        "Laurens",
        "Varina",
        "Palmer",
        "Gilmore City",
    ]:
        pt = (
            g.GeoSeries([Point(float(q.INTPTLON), float(q.INTPTLAT))], crs=4326)
            .to_crs(26915)
            .iloc[0]
        )
        off = {
            "Pocahontas": (12, 15),
            "Laurens": (10, 13),
            "Fonda": (7, 14),
            "Gilmore City": (-8, 15),
        }.get(q.NAME, (7, 12))
        ax.annotate(
            q.NAME,
            (pt.x, pt.y),
            xytext=off,
            textcoords="offset points",
            ha="right" if q.NAME == "Gilmore City" else "left",
            weight="bold",
            fontsize=11,
            color=ink,
            bbox={"facecolor": bg, "alpha": 0.88, "edgecolor": "none", "pad": 1.5},
            zorder=6,
        )
ax.set_xlim(bb[0] - 1000, bb[2] + 1000)
ax.set_ylim(bb[1] - 1000, bb[3] + 1000)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_color("#d4dedd")
x0, x1 = ax.get_xlim()
y0, y1 = ax.get_ylim()
x = x0 + 0.04 * (x1 - x0)
y = y0 + 0.045 * (y1 - y0)
ax.plot([x, x + 5000], [y, y], color=ink, lw=3)
ax.text(x, y + 500, "5 km", color=ink)
ax.text(0.97, 0.97, "N ↑", transform=ax.transAxes, ha="right", color=ink)
fig.suptitle(
    "Where potential demand locations are\nPocahontas County, Iowa",
    x=0.12,
    ha="left",
    fontsize=21,
    color=ink,
    y=0.97,
)
handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=red,
        markersize=5,
        label="4,894 address records (location proxy)",
    ),
    Line2D([0], [0], color=teal, lw=1.7, label="Main roads"),
    Line2D([0], [0], color="#b1bfc0", lw=1, label="Local roads"),
]
fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.065),
    frameon=False,
    ncol=3,
    fontsize=10,
)
fig.text(
    0.12,
    0.023,
    "Dots are observed address locations, not trip requests, residents, or verified residential buildings.\nSources: USDOT National Address Database (compiled 30 Sep 2026; State of Iowa contribution),\nCensus TIGER/Line 2025 roads and places. Retrieved 1 Dec 2026. Coordinates are not snapped to roads.",
    fontsize=9,
    color="#526467",
)
plt.subplots_adjust(top=0.87, bottom=0.13)
fig.savefig(O / "pocahontas-address-demand-proxy.png", dpi=190, bbox_inches="tight")
fig.savefig(O / "pocahontas-address-demand-proxy.pdf", bbox_inches="tight")
(
    O / "methods.txt"
).write_text("""Potential demand LOCATION proxy — not observed transportation demand.
USDOT NAD FeatureServer/0: https://services.arcgis.com/xOi1kZaI0eWDREZv/ArcGIS/rest/services/Address_Points_from_National_Address_Database_view/FeatureServer/0
Service metadata states compiled September 30, 2026. Retrieved December 1, 2026.
Query: State=IA within Census Pocahontas road bounding box; 4956 records, verified against count query; all unique OBJECTID. Filter County=Pocahontas leaves 4894 records. All NAD_Source=State of Iowa. Placement=Unknown for all. Addr_Type=Unknown for 4893 county records and Chemical for 1; no residential/commercial filter possible. No address strings, owner information or names downloaded into the output. GeoJSON contains source IDs and coordinates only. Coincident points retained as records and overlap on map. Not random simulated demand; no demand rates or population weighting. All original coordinates preserved, not snapped to roads. Completeness and coordinate accuracy not independently validated.
Census TIGER/Line 2025 roads: https://www2.census.gov/geo/tiger/TIGER2025/ROADS/tl_2025_19151_roads.zip
Places: https://www2.census.gov/geo/tiger/TIGER2025/PLACE/tl_2025_19_place.zip
Map: EPSG26915. Main roads S1100/S1200, local S1400/S1630. Place outlines are administrative/statistical polygons, not residential cluster outlines. Crop matches prior county road plot. AI-assisted exploratory visualization.
""")
print(O / "pocahontas-address-demand-proxy.png")
