from study import *
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
from matplotlib import patheffects as pe
from shapely.geometry import Polygon
from itertools import product
from shapely.ops import transform

samples = {"A": (7, 9), "B": (8, 10), "C": (6, 10), "D": (4, 8), "E": (2, 3)}
ink = "#142F40"
sea = "#117872"
gold = "#CF4E1A"
blue = "#647A94"
light = "#F6F7F0"


def draw(r):
    k = r["type"]
    g = Net(r)
    tt = Transformer.from_crs(4326, r["crs"], always_xy=True)
    C = pd.read_csv(T / f"{k}-clusters.csv")
    cl = gp.read_file(prev / "counties.zip")
    obj = cl.loc[cl.GEOID == r["fips"]].to_crs(r["crs"])
    pts = gp.read_file(prior / f"points-{k}-{r['fips']}.geojson").to_crs(r["crs"])
    X = np.c_[pts.geometry.x, pts.geometry.y] / mi
    hubs = np.array(tt.transform(C.lon, C.lat)).T / mi
    h = int(C.loc[C.is_hub == 1, "id"].iloc[0])
    feats = json.loads((T / f"{k}-routes.geojson").read_text())["features"]
    routes = {}
    for t in feats:
        id1, id2 = t["properties"]["i"], t["properties"]["j"]
        for (a, b), coords in zip([(id1, id2), (id2, id1)], t["geometry"]["coordinates"]):
            routes[a, b] = np.array(tt.transform(*np.array(coords).T)).T / mi
    a, b = samples[k]
    ext = np.vstack([hubs] + [v for (i, j), v in routes.items() if i == h or (i, j) == (a, b)])
    wid, ht = 532, 480
    fig = plt.figure(figsize=(wid / 72, ht / 72), dpi=240)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    fig.patch.set_facecolor("#E6EDEB")
    xmid, ymid = (ext.min(0) + ext.max(0)) / 2
    scale = max(np.ptp(ext[:, 0]) / (wid - 74), np.ptp(ext[:, 1]) / (ht - 86))
    w = wid * scale
    z = ht * scale
    xmin = xmid - w / 2
    xmax = xmid + w / 2
    ymin = ymid - z / 2
    ymax = ymid + z / 2
    for geom in obj.geometry:
        for pg in geom.geoms if geom.geom_type == "MultiPolygon" else [geom]:
            ax.fill(
                *(np.array(pg.exterior.xy) / mi),
                facecolor=light,
                edgecolor="#8D9B9D",
                linewidth=0.65,
                zorder=0,
            )
    major = np.isin(g.road, ["motorway", "trunk", "primary", "secondary", "tertiary"])
    for mask, col, lw in [(~major, "#D3DAD8", 0.35), (major, "#ADBCBF", 0.74)]:
        xy = g.xy / mi
        use = g.ij[mask]
        ax.add_collection(LineCollection(xy[use], colors=col, linewidths=lw, zorder=1))
    ax.scatter(
        *X.T, s=0.7 if k != "E" else 1.8, color="#7D7482", alpha=0.35, edgecolors="none", zorder=2
    )
    for (i, j), route in routes.items():
        if i == h:
            ax.plot(*route.T, lw=2.2, color=sea, solid_capstyle="round", zorder=4)
    ax.plot(
        *hubs[[a - 1, b - 1]].T,
        color=ink,
        linestyle=(0, (2, 2)),
        lw=1.3,
        zorder=5,
        path_effects=[pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()],
    )
    ax.plot(
        *routes[a, b].T,
        color=gold,
        lw=2.9,
        zorder=6,
        solid_capstyle="round",
        path_effects=[pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()],
    )
    # Short leaders keep nearby center labels apart.
    marks = []
    for j in [h, a, b] + [i for i in C.id if i not in [h, a, b]]:
        u, v = hubs[j - 1]
        options = [(u, v)] + [
            (u + R * scale * np.cos(t), v + R * scale * np.sin(t))
            for R in [13, 19, 24, 30, 36]
            for t in np.arange(0, 2 * np.pi, np.pi / 6)
        ]
        for x, y in options:
            if all(np.hypot(x - z0, y - z1) > 23.5 * scale for z0, z1 in marks) and all(
                np.hypot(x - z0, y - z1) > 10 * scale for z0, z1 in np.delete(hubs, j - 1, axis=0)
            ):
                break
        marks.append((x, y))
        color = sea if j == h else gold if j in (a, b) else ink
        if (x, y) != (u, v):
            ax.plot([u, x], [v, y], lw=1.25, color=ink, zorder=7)
            ax.scatter(u, v, s=12, zorder=8, color=ink)
        ax.add_patch(
            Circle(
                (x, y), 10.5 * scale, facecolor=color, edgecolor="white", linewidth=1.3, zorder=10
            )
        )
        ax.text(
            x,
            y,
            str(j),
            fontsize=9.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=11,
            color="white",
        )
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    length = next(t for t in [50, 25, 20, 10, 5, 2, 1] if t / scale < 111)
    x = xmin + 17 * scale
    y = ymin + 17 * scale
    ax.plot([x, x + length], [y, y], lw=2, color=ink, zorder=15)
    for p0 in [x, x + length]:
        ax.plot([p0] * 2, [y - 2 * scale, y + 3 * scale], lw=1, color=ink, zorder=15)
    ax.text(
        x,
        y + 5.5 * scale,
        f"{length} mi",
        fontsize=8,
        color=ink,
        zorder=15,
        path_effects=[pe.Stroke(linewidth=3, foreground="white"), pe.Normal()],
    )
    ax.text(
        0.958,
        0.932,
        "N",
        ha="center",
        weight="bold",
        fontsize=9,
        transform=ax.transAxes,
        color=ink,
        path_effects=[pe.Stroke(linewidth=3, foreground="white"), pe.Normal()],
    )
    ax.annotate(
        "",
        xy=(0.958, 0.98),
        xytext=(0.958, 0.951),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.5, color=ink),
    )
    fig.savefig(T / f"{k}-map.png", dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    for r in rows:
        if len(sys.argv) == 1 or r["type"] in sys.argv[1:]:
            draw(r)
            print(r["county"], flush=True)
