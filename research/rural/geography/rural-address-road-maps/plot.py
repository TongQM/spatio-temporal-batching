from pathlib import Path
import os, json, collections

P = Path(__file__).resolve().parent
R = P / "raw"
T = P.parent / "rural-demand-typology/raw"
import numpy as np, geopandas as gpd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.backends.backend_pdf import PdfPages
from shapely.geometry import Point, box
from pyproj import Transformer

C = gpd.read_file(T / "counties.zip").to_crs(4326)
rows = [
    ("A", "40153", "Woodward", "OK", "Dominant town", "Woodward", -2000, 2000, 4000),
    (
        "B",
        "29139",
        "Montgomery",
        "MO",
        "Several towns + dispersed background",
        "Montgomery City",
        -1200,
        1200,
        3500,
    ),
    (
        "C",
        "26151",
        "Sanilac",
        "MI",
        "Many small centers + dispersion",
        "Sandusky",
        -4500,
        500,
        4000,
    ),
    ("D", "41057", "Tillamook", "OR", "Corridor settlement", "Tillamook", 2000, 1500, 3500),
    ("E", "32009", "Esmeralda", "NV", "Sparse settlement", "Dyer", 500, 1000, 2000),
]
ink = "#203943"
red = "#cc482f"
purple = "#7952a6"
major = "#357c89"
local = "#8c9e9e"
bg = "#faf8f2"
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": ink}
)
data = {}
summaries = []
for letter, fips, name, state, typ, town, dx, dy, h in rows:
    c = C[C.GEOID == fips]
    crs = c.estimate_utm_crs()
    county = c.to_crs(crs)
    roads = gpd.read_file(T / f"roads_{fips}.zip").to_crs(crs)
    b = gpd.read_file(R / f"overture_buildings_{fips}.geojson").to_crs(crs)
    q = b.representative_point()
    b = b[q.intersects(county.geometry.iloc[0])].copy()
    assert b.id.nunique() == len(b)
    bp = b.representative_point()
    polybox = box(*county.total_bounds)
    source_counts = collections.Counter()
    for val in b.sources:
        sources = json.loads(val) if isinstance(val, str) else val
        for s in sources:
            source_counts[s.get("dataset", "unknown")] += 1
    placement = {}
    if (R / f"nad_{fips}.json").exists():
        raw = json.loads((R / f"nad_{fips}.json").read_text())["features"]
        raw = [x for x in raw if x["attributes"].get("County") == name]
        a = gpd.GeoDataFrame(
            {"source_id": [x["attributes"]["OBJECTID"] for x in raw]},
            geometry=[Point(x["geometry"]["x"], x["geometry"]["y"]) for x in raw],
            crs=4326,
        ).to_crs(crs)
        placement = dict(collections.Counter(x["attributes"].get("Placement") for x in raw))
        label = "address records"
        col = red
    else:
        a = gpd.GeoDataFrame({"source_id": b.id}, geometry=bp, crs=crs)
        label = "mapped buildings"
        col = purple
    assert a.source_id.nunique() == len(a)
    a.to_crs(4326).to_file(P / f"points-{letter}-{fips}.geojson", driver="GeoJSON")
    pl = gpd.read_file(T / f"places_{fips[:2]}.zip")
    loc = pl[pl.NAME == town].iloc[0]
    trans = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = trans.transform(float(loc.INTPTLON), float(loc.INTPTLAT))
    x += dx
    y += dy
    if letter == "E":
        from scipy.spatial import cKDTree

        coords = np.column_stack([a.geometry.x, a.geometry.y])
        eligible = np.flatnonzero(np.linalg.norm(coords - np.array([x, y]), axis=1) < 10000)
        counts = cKDTree(coords).query_ball_point(coords[eligible], 1000, return_length=True)
        x, y = coords[eligible[np.argmax(counts)]]
    zoom = (x - h, y - h, x + h, y + h)
    zbb = box(*zoom)
    z = b[b.intersects(zbb)]
    info = {
        "type": letter,
        "fips": fips,
        "county": name,
        "state": state,
        "point_source": "USDOT NAD"
        if label == "address records"
        else "Overture individual building footprints",
        "point_count": len(a),
        "unique_point_coordinates": len(a.geometry.drop_duplicates()),
        "building_count": len(b),
        "building_sources": dict(source_counts),
        "placement": placement,
        "zoom_bbox_projected": zoom,
        "zoom_buildings": len(z),
        "crs": crs.to_string(),
    }
    summaries.append(info)
    data[letter] = dict(
        row=rows[len(data)],
        county=county,
        roads=roads,
        buildings=b,
        points=a,
        source=label,
        col=col,
        zoom=zoom,
        townxy=trans.transform(float(loc.INTPTLON), float(loc.INTPTLAT)),
        info=info,
    )
    print(letter, name, len(a), label, "buildings", len(b), "zoom", len(z), flush=True)
(P / "map-data-summary.json").write_text(json.dumps(summaries, indent=2))


def decorate(ax, bounds, scale):
    x0, y0, x1, y1 = bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(bg)
    x = x0 + 0.055 * (x1 - x0)
    y = y0 + 0.06 * (y1 - y0)
    ax.plot([x, x + scale], [y, y], color=ink, lw=2.6, zorder=8)
    ax.text(
        x,
        y + 0.025 * (y1 - y0),
        f"{scale / 1000:g} km" if scale >= 1000 else f"{scale:g} m",
        fontsize=9,
        zorder=8,
        bbox=dict(fc="white", ec="none", alpha=0.8, pad=1),
    )
    ax.text(0.96, 0.95, "N ↑", transform=ax.transAxes, ha="right", fontsize=10, zorder=8)
    for sp in ax.spines.values():
        sp.set_color("#c6d1d0")


def draw(ax, d, zoom=False, title=True):
    letter, fips, name, state, typ, town, *_ = d["row"]
    a = d["points"]
    b = d["buildings"]
    r = d["roads"]
    c = d["county"]
    if zoom:
        bounds = d["zoom"]
        bb = box(*bounds)
        rr = r[r.intersects(bb)]
        aa = a[a.intersects(bb)]
        build = b[b.intersects(bb)]
    else:
        cb = c.total_bounds
        span = max(cb[2] - cb[0], cb[3] - cb[1]) * 1.12
        cx = (cb[0] + cb[2]) / 2
        cy = (cb[1] + cb[3]) / 2
        bounds = (cx - span / 2, cy - span / 2, cx + span / 2, cy + span / 2)
        rr = r
        aa = a
        c.plot(ax=ax, color=bg, edgecolor="#bac8c6", linewidth=0.7, zorder=0)
    rr[rr.MTFCC.isin(["S1400", "S1630"])].plot(
        ax=ax, color=local, linewidth=0.75 if zoom else 0.35, alpha=0.9, zorder=1
    )
    priv = rr[rr.MTFCC == "S1740"]
    if len(priv):
        priv.plot(ax=ax, color="#c0c6bf", linewidth=0.5 if zoom else 0.25, alpha=0.8, zorder=1)
    rr[rr.MTFCC.isin(["S1100", "S1200"])].plot(
        ax=ax, color=major, linewidth=1.4 if zoom else 0.9, zorder=2
    )
    if zoom:
        build.plot(ax=ax, color=purple, edgecolor="#52317f", linewidth=0.18, alpha=0.7, zorder=3)
        if d["source"] == "address records":
            ax.scatter(
                aa.geometry.x, aa.geometry.y, s=3.5, c=red, alpha=0.80, edgecolors="none", zorder=4
            )
        else:
            ax.scatter(
                aa.geometry.x, aa.geometry.y, s=5, c=purple, alpha=0.82, edgecolors="none", zorder=4
            )
    else:
        ax.scatter(
            aa.geometry.x, aa.geometry.y, s=1.7, c=d["col"], alpha=0.78, edgecolors="none", zorder=4
        )
        x0, y0, x1, y1 = d["zoom"]
        ax.add_patch(
            Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, ec="#1d333d", lw=1.0, ls="--", zorder=5
            )
        )
    x, y = d["townxy"]
    if bounds[0] < x < bounds[2] and bounds[1] < y < bounds[3]:
        ax.annotate(
            town,
            (x, y),
            xytext=(8, 11),
            textcoords="offset points",
            fontsize=9,
            weight="bold",
            bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.5),
            zorder=6,
        )
    scale = 1000 if zoom else (20000 if bounds[2] - bounds[0] > 110000 else 10000)
    decorate(ax, bounds, scale)
    if title:
        sub = (
            f"{len(aa):,} {d['source']}"
            if not zoom
            else f"{len(build):,} buildings · detailed view"
        )
        ax.set_title(
            f"{letter}  {name} County, {state}\n{sub}",
            loc="left",
            fontsize=12,
            linespacing=1.6,
            pad=10,
            weight="bold",
        )


legend = [
    Line2D(
        [],
        [],
        marker="o",
        linestyle="",
        color=red,
        markersize=4,
        label="Original address coordinate",
    ),
    Line2D(
        [], [], marker="o", linestyle="", color=purple, markersize=4, label="One mapped building"
    ),
    Line2D([], [], color=major, lw=1.5, label="Major road"),
    Line2D([], [], color=local, lw=1, label="Local road"),
]
for zoom, fn in [(False, "all-five-source-locations"), (True, "all-five-road-detail")]:
    fig, axs = plt.subplots(2, 3, figsize=(18, 13))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.865, bottom=0.11, hspace=0.23, wspace=0.10)
    title = (
        "Individual locations against the road network"
        if not zoom
        else "Close-up: individual buildings against the road network"
    )
    fig.text(0.04, 0.96, title, fontsize=24, weight="bold")
    fig.text(
        0.04,
        0.92,
        "Five previously selected examples  |  No Census block points, no spatial bins, no road snapping",
        fontsize=12,
        color="#526971",
    )
    for ax, letter in zip(axs.flat, "ABCDE"):
        draw(ax, data[letter], zoom)
    ax = axs.flat[5]
    ax.axis("off")
    ax.text(
        0.02,
        0.95,
        "WHAT IS ACTUALLY MAPPED",
        transform=ax.transAxes,
        fontsize=13,
        weight="bold",
        va="top",
    )
    ax.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0, 0.87),
        frameon=False,
        fontsize=11,
        labelspacing=1.2,
    )
    text = (
        "A and D: public address records.\nB, C and E: individual building footprints.\nA purple point is placed within its own building;\nit does not summarize a block or grid cell."
        if not zoom
        else "Purple shapes are individual building footprints;\npurple dots mark buildings in B, C and E.\nRed points in A and D are original address records.\nRoads and footprints retain their source geometry."
    )
    ax.text(0.02, 0.53, text, transform=ax.transAxes, va="top", fontsize=11, linespacing=1.8)
    ax.text(
        0.02,
        0.26,
        "Buildings include nonresidential structures.\nNeither source measures observed trip demand.\nSource positional errors and omissions remain.\nMap scales differ; compare the scale bars.",
        transform=ax.transAxes,
        va="top",
        fontsize=10.5,
        linespacing=1.8,
    )
    fig.text(
        0.04,
        0.065,
        "Sources: USDOT NAD (Sep 2026); Overture Maps Nov 2026 buildings (including Microsoft and OpenStreetMap contributors); Census TIGER/Line 2025 roads.",
        fontsize=9.5,
        color="#526971",
    )
    fig.text(
        0.04,
        0.043,
        "Building extracts: ODbL. Points retain source locations; no bins or road snapping. All retained county records shown, with coincident points overlapping.",
        fontsize=9.5,
        color="#526971",
    )
    fig.text(
        0.04,
        0.021,
        "These maps replace the block-reference-point illustrations. The previous five-type classification has not been refitted using these different data sources.",
        fontsize=9.5,
        color="#526971",
    )
    fig.savefig(P / f"{fn}.png", dpi=180, facecolor="white")
    fig.savefig(P / f"{fn}.pdf")
    plt.close(fig)
with PdfPages(P / "five-counties-overview-and-detail.pdf") as pdf:
    for letter, d in data.items():
        _, fips, name, state, typ, *_ = d["row"]
        fig, axs = plt.subplots(1, 2, figsize=(16, 8.7))
        fig.subplots_adjust(left=0.04, right=0.98, top=0.79, bottom=0.16, wspace=0.10)
        fig.text(
            0.04,
            0.95,
            f"{letter}  {name} County, {state}: individual locations and roads",
            fontsize=22,
            weight="bold",
        )
        fig.text(
            0.04,
            0.90,
            f"{typ}  |  {len(d['points']):,} {d['source']}  |  Source positions retained, without aggregation",
            fontsize=12,
            color="#526971",
        )
        draw(axs[0], d, False, False)
        draw(axs[1], d, True, False)
        axs[0].set_title(
            "County overview — dashed box marks the detailed view", loc="left", fontsize=11, pad=12
        )
        axs[1].set_title(
            "Detailed view — individual building footprints", loc="left", fontsize=11, pad=12
        )
        fig.legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.095),
            frameon=False,
            ncol=4,
            fontsize=11,
        )
        fig.text(
            0.04,
            0.055,
            "Sources: USDOT NAD; Overture Maps buildings, Nov 2026 (ODbL, including Microsoft and OpenStreetMap contributors); Census TIGER/Line 2025 roads.",
            fontsize=9,
        )
        fig.text(
            0.04,
            0.03,
            "Building locations are not verified occupied homes. Address positions vary in accuracy. These are location proxies, not measured transportation demand.",
            fontsize=9,
        )
        fig.savefig(P / f"{letter}-{fips}-overview-detail.png", dpi=180, facecolor="white")
        pdf.savefig(fig)
        plt.close(fig)
print("ALL MAPS COMPLETE", flush=True)
