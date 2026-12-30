"""Map official address locations and road geometry around HCT's routes."""

from pathlib import Path
import json
import hashlib

import geopandas as gpd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patheffects as pe
from pyproj import Transformer
from shapely.geometry import box
import shapely

P = Path(__file__).resolve().parent
OLD = P.parent / "hct-rural-definition"
CRS = 26917
project = Transformer.from_crs(4326, CRS, always_xy=True).transform
NAMES = [
    "Braddock",
    "East McKeesport",
    "East Pittsburgh",
    "Liberty",
    "McKeesport",
    "Monroeville",
    "North Braddock",
    "North Versailles",
    "Pitcairn",
    "Port Vue",
    "Swissvale",
    "Turtle Creek",
    "Wall",
    "White Oak",
    "Wilkins",
    "Wilmerding",
]
COLORS = {"East Pittsburgh": "#087c57", "Monroeville": "#922eb6", "McKeesport": "#1764ba"}
RED = "#ba4230"
BLUE = "#e7f0f3"
BACK = "#faf6ec"


def read(path):
    return gpd.read_file(path).to_crs(CRS)


muni = read(OLD / "allegheny-municipalities-2020.geojson")
served = muni[muni.BASENAME.isin(NAMES)].copy()
assert len(served) == 16
region = served.geometry.union_all()
ua = read(OLD / "pittsburgh-ua-2020.geojson").geometry.union_all()
shapely.prepare(region)
shapely.prepare(ua)
all_addresses = read(P / "raw/addresses.geojson")
addresses = all_addresses[all_addresses.STATUS.eq("ACTIVE")].copy()
buildings = read(P / "raw/buildings.geojson")
assert addresses.OBJECTID.is_unique and buildings.OBJECTID.is_unique
assert addresses.geometry.geom_type.eq("Point").all()
addresses["in_served_municipality"] = shapely.covers(region, addresses.geometry.array)
addresses["in_2020_pittsburgh_ua"] = shapely.covers(ua, addresses.geometry.array)
local = addresses[addresses.in_served_municipality]
roads = {
    name: read(OLD / (name + ".geojson"))
    for name in ["primary-roads", "secondary-roads", "local-roads"]
}
water = read(OLD / "water.geojson")
routes = read(OLD / "hct-study-routes.geojson")
stops = read(OLD / "hct-study-stops.geojson")
assert all(ua.covers(g) for g in routes.geometry)
assert stops.geometry.covered_by(ua).all()
assert len(stops) == 156

metrics = {
    "created": "2026-12-03",
    "crs": "EPSG:26917",
    "address_layer": json.loads((P / "raw/addresses-metadata.json").read_text())["name"],
    "building_layer": json.loads((P / "raw/buildings-metadata.json").read_text())["name"],
    "queried_bbox": [-79.91, 40.305, -79.69, 40.475],
    "address_records_in_bbox_before_status_filter": len(all_addresses),
    "active_address_records_in_bbox": len(addresses),
    "building_records_in_bbox": len(buildings),
    "address_records_in_16_municipalities": len(local),
    "distinct_address_coordinates_in_16_municipalities": len(
        set(zip(local.geometry.x, local.geometry.y))
    ),
    "address_records_in_16_municipalities_inside_ua": int(local.in_2020_pittsburgh_ua.sum()),
    "percent_address_records_inside_ua": float(local.in_2020_pittsburgh_ua.mean() * 100),
    "percent_municipality_area_inside_ua": float(region.intersection(ua).area / region.area * 100),
    "municipality_area_sqkm_including_water": float(region.area / 1e6),
    "address_status_counts": {
        str(k): int(v) for k, v in local.STATUS.value_counts(dropna=False).items()
    },
    "address_type_counts_uninterpreted": {
        str(k): int(v) for k, v in local.ADDRESS_TY.value_counts(dropna=False).items()
    },
    "limitations": "Municipalities are context, not an official service catchment. Only ACTIVE address records are plotted; active status does not establish occupancy. Addresses include nonresidential and multiple-unit records, not population or observed transportation demand. No road snapping or sampling. Roads are context geometry, not a validated drivable routing graph. Archived routes have no effective date.",
}
(P / "spatial-summary.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2), flush=True)
served.to_crs(4326).to_file(P / "hct-served-municipalities.geojson", driver="GeoJSON")
local.to_crs(4326).to_file(P / "addresses-in-served-municipalities.geojson", driver="GeoJSON")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})


def cut(frame, bounds):
    mask = box(*bounds)
    selected = frame[frame.intersects(mask)].copy()
    selected.geometry = selected.geometry.intersection(mask)
    return selected[~selected.is_empty]


def scale(ax, bounds, metres):
    x0, y0, x1, y1 = bounds
    x = x0 + (x1 - x0) * 0.055
    y = y0 + (y1 - y0) * 0.055
    ax.plot([x, x + metres], [y, y], lw=2.2, color="#283642", zorder=20)
    ax.text(
        x + metres / 2,
        y + (y1 - y0) * 0.018,
        f"{metres / 1000:g} km",
        ha="center",
        fontsize=9,
        zorder=21,
        bbox={"fc": "white", "ec": "none", "alpha": 0.9, "pad": 1},
    )


def draw(ax, bounds, detail=False):
    ax.set_facecolor(BACK)
    gpd.GeoSeries([ua.intersection(box(*bounds))], crs=CRS).plot(
        ax=ax, color=BLUE, edgecolor="#87a0ac", linewidth=0.6, zorder=0
    )
    if detail:
        cut(buildings, bounds).plot(
            ax=ax, color="#d0c5bd", edgecolor="#b7a89d", linewidth=0.25, zorder=2
        )
    for name, width in [
        ("local-roads", 0.5 if detail else 0.26),
        ("secondary-roads", 1.0 if detail else 0.6),
        ("primary-roads", 1.4 if detail else 0.9),
    ]:
        cut(roads[name], bounds).plot(
            ax=ax, color="#8a9499" if detail else "#aab4b9", linewidth=width, zorder=3
        )
    cut(water, bounds).plot(ax=ax, color="#9ecede", edgecolor="none", zorder=4)
    ap = addresses.cx[bounds[0] : bounds[2], bounds[1] : bounds[3]]
    other = ap[~ap.in_served_municipality]
    within = ap[ap.in_served_municipality]
    ax.scatter(
        other.geometry.x,
        other.geometry.y,
        s=2.4 if detail else 0.65,
        c="#8b827d",
        alpha=0.5,
        lw=0,
        zorder=5,
        rasterized=False,
    )
    ax.scatter(
        within.geometry.x,
        within.geometry.y,
        s=3.4 if detail else 0.8,
        c=RED,
        alpha=0.85,
        lw=0,
        zorder=6,
        rasterized=False,
    )
    cut(served, bounds).boundary.plot(
        ax=ax, color="#4e5a62", linestyle=(0, (4, 3)), linewidth=0.75, zorder=7
    )
    for _, row in routes.iterrows():
        gpd.GeoSeries([row.geometry], crs=CRS).plot(
            ax=ax, color="white", linewidth=2.8 if detail else 3.1, zorder=8
        )
        gpd.GeoSeries([row.geometry], crs=CRS).plot(
            ax=ax, color=COLORS[row.route], linewidth=1.6 if detail else 1.9, zorder=9
        )
    hx, hy = project(-79.82444, 40.38651)
    ax.scatter(
        [hx],
        [hy],
        s=125 if detail else 140,
        marker="*",
        c="#f0c24d",
        edgecolor="#27343c",
        linewidth=0.8,
        zorder=12,
    )
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#ccd4d8")
    scale(ax, bounds, 500 if detail else 2000)
    ax.text(
        0.96,
        0.96,
        "N ↑",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        zorder=22,
        bbox={"fc": "white", "ec": "none", "alpha": 0.9, "pad": 2},
    )


def label(ax, lon, lat, text, dx=0, dy=0, size=10):
    x, y = project(lon, lat)
    ax.text(
        x + dx,
        y + dy,
        text,
        ha="center",
        fontsize=size,
        color="#26323c",
        zorder=15,
        path_effects=[pe.withStroke(linewidth=3.5, foreground="white", alpha=0.95)],
    )


zoom_specs = [
    ("A", "Braddock / North Braddock", -79.865, 40.405),
    ("B", "Monroeville", -79.777, 40.429),
    ("C", "McKeesport / White Oak", -79.813, 40.341),
]
zooms = []
for letter, title, lon, lat in zoom_specs:
    x, y = project(lon, lat)
    zooms.append((letter, title, (x - 2000, y - 2000, x + 2000, y + 2000)))

x0, y0, x1, y1 = region.bounds
bounds = (x0 - 650, y0 - 650, x1 + 650, y1 + 650)
fig = plt.figure(figsize=(12, 12), facecolor="white")
fig.text(
    0.055,
    0.961,
    "HCT communities: address locations and the road network",
    fontsize=18,
    color="#243440",
)
fig.text(
    0.055,
    0.934,
    "Eastern Pittsburgh · official address coordinates · Census 2020 urban-area context",
    fontsize=11,
    color="#536570",
)
ax = fig.add_axes([0.055, 0.16, 0.89, 0.745])
draw(ax, bounds)
for letter, title, b in zooms:
    ax.add_patch(
        Rectangle(
            (b[0], b[1]),
            b[2] - b[0],
            b[3] - b[1],
            fill=False,
            edgecolor="#1c2730",
            lw=1.25,
            zorder=16,
        )
    )
    ax.text(
        b[0] + 100,
        b[3] - 300,
        letter,
        color="white",
        fontsize=12,
        zorder=18,
        bbox={"fc": "#263640", "ec": "none", "pad": 3},
    )
for name, lon, lat, dx, dy in [
    ("Swissvale", -79.885, 40.424, -200, 250),
    ("Braddock", -79.870, 40.400, -250, -200),
    ("Turtle Creek", -79.825, 40.405, 0, 250),
    ("Monroeville", -79.758, 40.447, 0, 0),
    ("Pitcairn", -79.776, 40.404, 0, -150),
    ("McKeesport", -79.855, 40.346, -100, 0),
    ("White Oak", -79.800, 40.336, 350, -150),
    ("North Versailles", -79.805, 40.376, 650, 0),
]:
    label(ax, lon, lat, name, dx, dy)
hx, hy = project(-79.82444, 40.38651)
ax.annotate(
    "Walmart transfer hub",
    (hx, hy),
    xytext=(hx - 4400, hy - 250),
    fontsize=9.5,
    zorder=22,
    arrowprops={"arrowstyle": "-", "color": "#263640", "lw": 1},
    bbox={"fc": "white", "ec": "none", "alpha": 0.95, "pad": 2},
)
handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        lw=0,
        color=RED,
        markersize=4,
        label="Address point in a served municipality",
    ),
    Line2D([0], [0], color="#4e5a62", lw=0.8, ls="--", label="Boundary of a served municipality"),
    Patch(fc=BLUE, ec="#87a0ac", label="2020 Pittsburgh Urban Area"),
    *[Line2D([0], [0], color=c, lw=2, label=n + " route") for n, c in COLORS.items()],
]
fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.088),
    ncol=3,
    frameon=False,
    fontsize=9.5,
    columnspacing=1.8,
)
fig.text(
    0.055,
    0.067,
    "Points are ACTIVE address records, not households or riders. Gray points show surrounding communities.",
    fontsize=9,
    color="#46535c",
)
fig.text(
    0.055,
    0.047,
    "Municipal boundaries are context, not a service catchment. Routes: project archive; effective service date unspecified.",
    fontsize=9,
    color="#46535c",
)
fig.text(
    0.055,
    0.026,
    "Sources: Allegheny County / PASDA (2026-11-30 address layer); Census TIGERweb roads and 2020 boundaries. Map: 2026-12-03.",
    fontsize=8.3,
    color="#697780",
)
fig.savefig(P / "hct-addresses-roads-overview.png", dpi=220, facecolor="white")
fig.savefig(P / "hct-addresses-roads-overview.pdf", facecolor="white")

detail = plt.figure(figsize=(18, 7.4), facecolor="white")
detail.text(0.035, 0.951, "Three neighborhoods at the same scale", fontsize=20, color="#243440")
detail.text(
    0.035,
    0.912,
    "Each window is 4 × 4 km. Address coordinates and building footprints are shown without sampling, snapping or jitter.",
    fontsize=11,
    color="#536570",
)
for i, (letter, title, b) in enumerate(zooms):
    da = detail.add_axes([0.035 + i * 0.325, 0.20, 0.30, 0.65])
    draw(da, b, True)
    da.set_title(letter + "  " + title, loc="left", pad=10, fontsize=12)
detail_handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        lw=0,
        color=RED,
        markersize=4,
        label="Address point (served municipality)",
    ),
    Patch(fc="#d0c5bd", ec="#b7a89d", label="Building footprint"),
    Line2D([0], [0], color="#8a9499", lw=1, label="Road"),
    *[Line2D([0], [0], color=c, lw=2, label=n + " route") for n, c in COLORS.items()],
]
detail.legend(
    handles=detail_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.105),
    ncol=6,
    frameon=False,
    fontsize=10,
)
detail.text(
    0.035,
    0.075,
    "ACTIVE address records include residential and nonresidential locations; overlapping records remain overlapping. Road crossings do not establish connected junctions.",
    fontsize=9.5,
    color="#46535c",
)
detail.text(
    0.035,
    0.044,
    "Sources: Allegheny County / PASDA address and building layers (2026-11-30 publication); Census TIGERweb; project HCT route archive.",
    fontsize=9.5,
    color="#697780",
)
detail.savefig(P / "hct-neighborhood-details.png", dpi=220, facecolor="white")
detail.savefig(P / "hct-neighborhood-details.pdf", facecolor="white")
with PdfPages(P / "hct-settlements-and-roads.pdf") as pdf:
    pdf.savefig(fig)
    pdf.savefig(detail)
plt.close("all")
print("Saved overview, details and combined PDF", flush=True)
