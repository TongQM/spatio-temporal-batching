from pathlib import Path
import os

P = Path(__file__).resolve().parent
import json, numpy as np, pandas as pd, geopandas as gpd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pyproj import Transformer
from analyze import load, FEATURES
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

A = json.loads((P / "analysis-summary.json").read_text())
F = pd.read_csv(P / "classified-counties.csv", dtype={"FIPS": str})
C = gpd.read_file(P / "raw/counties.zip")
styles = {
    3: ("A", "Dominant town + rural hinterland", "#a84324"),
    4: ("B", "Several towns + dispersed residents", "#946328"),
    1: ("C", "Many small centers + broad dispersion", "#367e72"),
    2: ("D", "Elongated / corridor settlement", "#3f6f94"),
    5: ("E", "Sparse, weak-center settlement", "#85609a"),
}
order = [3, 4, 1, 2, 5]
labels = {
    "40153": {
        "Woodward": (-22, -18),
        "Mooreland": (8, 8),
        "Fort Supply": (-5, 12),
        "Sharon": (8, -13),
    },
    "29139": {
        "Montgomery City": (-67, 9),
        "Wellsville": (9, 9),
        "New Florence": (12, -7),
        "Rhineland": (-48, -16),
    },
    "26151": {
        "Sandusky": (10, 5),
        "Marlette": (8, -13),
        "Croswell": (10, 8),
        "Deckerville": (10, 8),
    },
    "41057": {"Tillamook": (10, 4), "Pacific City": (-55, -16), "Nehalem": (10, 8)},
    "32009": {"Goldfield": (8, 6), "Silver Peak": (9, 5), "Dyer": (8, -12)},
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "text.color": "#203943",
    }
)


def map_panel(ax, row):
    fips = row["FIPS"]
    cl = int(row["cluster"])
    letter, title, col = styles[cl]
    xy, w, d, crs = load(fips)
    county = C[C.GEOID == fips].to_crs(crs)
    roads = gpd.read_file(P / f"raw/roads_{fips}.zip").to_crs(crs)
    places = gpd.read_file(P / f"raw/places_{fips[:2]}.zip")
    places = places[places.NAME.isin(labels[fips])].to_crs(crs)
    # Convert all geometry to km so the scale bar and location units agree.
    county.geometry = county.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
    roads.geometry = roads.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
    places.geometry = places.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
    ax.set_facecolor("#edf3f3")
    county.plot(ax=ax, color="#f9f7f1", edgecolor="#bbc8c7", linewidth=0.7, zorder=0)
    local = roads[roads.MTFCC.isin(["S1400", "S1630"])]
    major = roads[roads.MTFCC.isin(["S1100", "S1200"])]
    local.plot(ax=ax, color="#aab9bc", linewidth=0.30, alpha=0.75, zorder=1)
    major.plot(ax=ax, color="#6c8a94", linewidth=0.75, alpha=0.9, zorder=2)
    sizes = np.select([w < 10, w < 50, w < 200], [3, 9, 23], default=48)
    # Ascending weights: a large populated block remains visible above smaller ones.
    ii = np.argsort(w)
    ax.scatter(
        xy[ii, 0],
        xy[ii, 1],
        s=sizes[ii],
        c="#c94d35",
        alpha=0.70,
        edgecolors="white",
        linewidths=0.17,
        zorder=3,
    )
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    for name, offset in labels[fips].items():
        q = places[places.NAME == name]
        if len(q) == 0:
            continue
        p = q.iloc[0]
        x, y = tr.transform(float(p.INTPTLON), float(p.INTPTLAT))
        x /= 1000
        y /= 1000
        ax.annotate(
            name,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.1,
            weight="medium",
            bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.5),
            arrowprops=dict(arrowstyle="-", lw=0.45, color="#536b72"),
            zorder=5,
        )
    b = county.total_bounds
    span = max(b[2] - b[0], b[3] - b[1])
    cx = (b[0] + b[2]) / 2
    cy = (b[1] + b[3]) / 2
    span *= 1.16
    ax.set_xlim(cx - span / 2, cx + span / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    ax.set_aspect("equal")
    length = 20 if span > 110 else 10
    x = cx - span * 0.43
    y = cy - span * 0.43
    ax.plot([x, x + length], [y, y], color="#203943", lw=2.5)
    ax.text(x, y + span * 0.025, f"{length} km", fontsize=8)
    ax.text(0.94, 0.94, "N ↑", transform=ax.transAxes, ha="right", fontsize=10)
    n = int((F.cluster == cl).sum())
    ax.set_title(
        f"{letter}  {title}\n{row['County_Name']}, {row['State']}  ·  sample group n = {n}",
        loc="left",
        fontsize=11.2,
        pad=11,
        color=col,
        linespacing=1.6,
    )
    ax.text(
        0.02,
        0.015,
        f"{int(row['pop_total']):,} residents  ·  {int(row['n_blocks']):,} populated blocks",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=2),
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd6d4")


fig, axs = plt.subplots(2, 3, figsize=(18, 13.5))
fig.subplots_adjust(left=0.035, right=0.98, top=0.86, bottom=0.105, hspace=0.24, wspace=0.10)
fig.text(
    0.035,
    0.965,
    "Five exploratory patterns of rural residential demand locations",
    fontsize=23,
    weight="bold",
)
fig.text(
    0.035,
    0.928,
    "Population-weighted Census block reference points + roads  |  50 nonmetro counties  |  Actual representative counties",
    fontsize=12.5,
    color="#526971",
)
for ax, cl in zip(axs.flat, order):
    r = F[F.FIPS == A["representatives"][cl - 1]["FIPS"]].iloc[0].to_dict()
    map_panel(ax, r)
    single, sa = plt.subplots(figsize=(9, 9))
    single.subplots_adjust(left=0.06, right=0.96, top=0.89, bottom=0.09)
    map_panel(sa, r)
    single.text(
        0.06,
        0.035,
        "Dots: 2020 Census block internal points, sized by population. Roads: TIGER/Line 2025.\nPopulation locations are a proxy, not observed trips or exact residential addresses.",
        fontsize=9,
        color="#526971",
    )
    single.savefig(P / f"type-{styles[cl][0]}-{r['FIPS']}.png", dpi=180, facecolor="white")
    single.savefig(P / f"type-{styles[cl][0]}-{r['FIPS']}.pdf")
    plt.close(single)
ax = axs.flat[5]
ax.axis("off")
ax.text(
    0.02, 0.97, "READING THE MAPS", transform=ax.transAxes, fontsize=14, weight="bold", va="top"
)
ax.text(
    0.02,
    0.88,
    "Each dot is one populated Census block.\nSize indicates resident population:",
    transform=ax.transAxes,
    fontsize=11,
    linespacing=1.6,
    va="top",
)
for yy, sz, lab in zip(
    [0.74, 0.67, 0.60, 0.53], [3, 9, 23, 48], ["1–9 residents", "10–49", "50–199", "200 or more"]
):
    ax.scatter([0.06], [yy], s=sz, c="#c94d35", transform=ax.transAxes)
    ax.text(0.13, yy, lab, transform=ax.transAxes, va="center", fontsize=11)
ax.text(
    0.02,
    0.44,
    "A provisional typology",
    transform=ax.transAxes,
    fontsize=12,
    weight="bold",
    va="top",
)
ax.text(
    0.02,
    0.38,
    "K-means favors five; Ward favors three.\nSome counties change groups with the settings.\nThese are residential patterns, not trip purposes.",
    transform=ax.transAxes,
    fontsize=10.5,
    linespacing=1.7,
    va="top",
)
ax.text(
    0.02,
    0.18,
    "Map scales differ: compare scale bars.\nRoads stop at the county boundary in these files;\nthis does not imply actual dead ends.",
    transform=ax.transAxes,
    fontsize=10.5,
    linespacing=1.7,
    va="top",
)
fig.text(
    0.035,
    0.065,
    "Sources: U.S. Census 2020 blocks and county boundaries; TIGER/Line 2025 roads; USDA ERS 2023 RUCC (codes 6–9).",
    fontsize=10,
    color="#526971",
)
fig.text(
    0.035,
    0.043,
    "Block internal points are geographic reference points, not household coordinates. Residential population is a demand-location proxy, not observed transport demand.",
    fontsize=10,
    color="#526971",
)
fig.text(
    0.035,
    0.021,
    "Sample: 48 counties selected by region × rural category, plus Pocahontas (IA) and Windsor (VT). Sample shares do not estimate national prevalence.",
    fontsize=10,
    color="#526971",
)
fig.savefig(P / "representative-types.png", dpi=180, facecolor="white")
fig.savefig(P / "representative-types.pdf")
plt.close(fig)
# Diagnostics retained separately so the main maps stay readable.
X = StandardScaler().fit_transform(F[FEATURES])
emb = PCA(n_components=2).fit_transform(X)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
fig.subplots_adjust(bottom=0.22, wspace=0.28)
for cl in order:
    sel = F.cluster == cl
    l, t, c = styles[cl]
    axs[0].scatter(emb[sel, 0], emb[sel, 1], label=l + "  " + t, color=c, s=40)
    r = F.index[F.FIPS == A["representatives"][cl - 1]["FIPS"]][0]
    axs[0].annotate(
        l, (emb[r, 0], emb[r, 1]), xytext=(6, 7), textcoords="offset points", weight="bold"
    )
axs[0].set(
    xlabel="Principal component 1",
    ylabel="Principal component 2",
    title="All 50 counties in feature space",
)
axs[0].legend(fontsize=7, loc="best")
scores = A["scores"]
axs[1].plot([s["k"] for s in scores], [s["silhouette"] for s in scores], "-o", color="#3f6f94")
axs[1].set(
    xlabel="Number of groups (k)",
    ylabel="Mean silhouette score",
    title="Weak separation; k = 5 is a provisional choice",
    ylim=(0, 0.4),
)
for s in scores:
    axs[1].annotate(
        f"{s['silhouette']:.3f}",
        (s["k"], s["silhouette"]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )
fig.text(
    0.05,
    0.07,
    "Sensitivity: ARI = 0.55–0.76 when changing the local-density radius or using housing weights.\nWard linkage prefers k = 3; the evidence does not establish a unique nationwide number of types.",
    fontsize=10,
)
fig.savefig(P / "clustering-diagnostics.png", dpi=170)
plt.close(fig)
alt = []
for k in range(2, 8):
    pred = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    alt.append(
        {
            "k": k,
            "silhouette": silhouette_score(X, pred),
            "ARI_to_main_k5": adjusted_rand_score(F.cluster, pred),
        }
    )
(P / "ward-sensitivity.json").write_text(json.dumps(alt, indent=2))
print("MAPS COMPLETE; Ward sensitivity:", alt, flush=True)
