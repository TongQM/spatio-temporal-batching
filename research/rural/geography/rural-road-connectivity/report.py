from pathlib import Path
import sys
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.lib.styles import getSampleStyleSheet
import numpy as np, pandas as pd
from maps import samples

P = Path(__file__).resolve().parent
T = P / "results"
S = pd.read_csv(T / "summary.csv").set_index("code")
A = pd.read_csv(T / "audit.csv").set_index("code")
D = pd.read_csv(T / "route-comparison.csv")
C = pd.read_csv(T / "clusters.csv")
Z = pd.read_csv(T / "sensitivity.csv")
U = pd.read_csv(T / "fixed-panel-hubs.csv")
for name, f in [
    ("rg", "Arial"),
    ("bd", "Arial Bold"),
    ("big", "Georgia"),
    ("bigb", "Georgia Bold"),
]:
    path = Path("/System/Library/Fonts/Supplemental") / (f + ".ttf")
    if not path.exists():
        import matplotlib.font_manager as fm

        path = fm.findfont(
            fm.FontProperties(
                family="DejaVu Serif" if name.startswith("big") else "DejaVu Sans",
                weight="bold" if name in ("bd", "bigb") else "regular",
            )
        )
    pdfmetrics.registerFont(TTFont(name, str(path)))
W, H = 1024, 720
book = canvas.Canvas(
    str(P / "five-counties-road-connectivity.pdf"), pagesize=(W, H), pageCompression=1
)
book.setTitle("Road detours and hub dependence in five rural counties")
book.setAuthor("Rural last-mile transportation research")
ink = "#122E40"
sea = "#096E6A"
grey = "#506574"
line = "#CBD7D7"
pale = "#EAF3F0"
gold = "#BB471C"
warm = "#FAEDE5"
white = "#FFFFFF"
off = "#F5F7F6"


def box(x, y, w, h, color):
    book.setFillColor(HexColor(color))
    book.rect(x, H - y - h, w, h, fill=1, stroke=0)


def rule(x, y, w, color=line, size=0.7):
    book.setStrokeColor(HexColor(color))
    book.setLineWidth(size)
    book.line(x, H - y, x + w, H - y)


def tx(x, y, s, sz=12, face="rg", color=ink, align="l", limit=None):
    s = str(s)
    if limit and pdfmetrics.stringWidth(s, face, sz) > limit:
        print("OVER", pg, s, pdfmetrics.stringWidth(s, face, sz), limit)
    book.setFillColor(HexColor(color))
    book.setFont(face, sz)
    {"l": book.drawString, "c": book.drawCentredString, "r": book.drawRightString}[align](
        x, H - y, s
    )


def wrap(x, y, w, st, sz=12, lead=16, face="rg", color=ink, maxlines=None):
    ls = simpleSplit(st, face, sz, w)
    if maxlines and len(ls) > maxlines:
        print("LONG", pg, st, len(ls))
    for i, s in enumerate(ls):
        tx(x, y + lead * i, s, sz, face, color)
    return y + len(ls) * lead


def header(num, tag, title, sub=None):
    global pg
    pg = num
    book.bookmarkPage("page" + str(num))
    book.addOutlineEntry(title, "page" + str(num))
    box(0, 0, W, 5, sea)
    tx(40, 32, "RURAL LAST-MILE TRANSIT     /     NETWORK ANALYSIS", 10, "bd", sea)
    tx(984, 32, tag.upper(), 10, "bd", grey, "r")
    tx(40, 77, title, 29, "bigb", ink, "l", 955)
    if sub:
        tx(40, 105, sub, 13, "rg", grey, "l", 950)


def footer():
    rule(40, 680, 944)
    tx(
        40,
        701,
        "Roads © OpenStreetMap contributors, ODbL   /   Locations from USDOT NAD and Overture Maps   /   County outlines from the U.S. Census Bureau",
        9,
        "rg",
        grey,
    )
    book.linkURL(
        "https://www.openstreetmap.org/copyright", (39, 14, 232, 31), relative=0, thickness=0
    )
    tx(984, 701, f"{pg:02d}   /   11", 10, "bd", sea, "r")
    book.showPage()


def heading(y, arr, align="r", sz=10):
    for x, t in arr:
        tx(x, y, t, sz, "bd", grey, "l" if x in [40, 44, 45, 46, 48, 51, 52, 590, 595] else align)


def pc(x):
    return f"{x * 100:.1f}%"


def tagbar(x, y, val, mx=0.65, wd=108, color=sea):
    box(x, y - 8, wd, 7, "#E0E9E8")
    box(x, y - 8, wd * val / mx, 7, color)


def ids(k):
    return C[C.code == k], D[D.code == k]


keys = "ABCDE"
states = {"A": "OK", "B": "MO", "C": "MI", "D": "OR", "E": "NV"}
header(
    1,
    "Five counties     /     44 cluster centers     /     181 pairs",
    "Do rural routes behave like a star?",
)
wrap(
    40,
    111,
    938,
    "Woodward is the strongest candidate for a multi-spoke star. Tillamook has the largest median proportional detour, yet a two-way corridor fits its distances with just 5.3% error. Long detours alone are a poor test of hub dependence.",
    15.2,
    21,
    "rg",
    ink,
    3,
)
tx(40, 185, "How much farther by road?", 17, "bigb")
tx(
    984,
    185,
    "All selected pairs, including trips to the hub. Each column is summarized separately.",
    11,
    "rg",
    grey,
    "r",
)
heading(
    216,
    [
        (46, "COUNTY"),
        (314, "PAIRS"),
        (443, "MEDIAN ROAD"),
        (592, "MEDIAN EXTRA"),
        (756, "MEDIAN ROAD / AIR"),
        (975, "90TH PCT. EXTRA"),
    ],
)
for u, k in enumerate(keys):
    s = S.loc[k]
    y = 244 + 29 * u
    if u % 2 == 0:
        box(40, y - 18, 944, 27, off)
    tx(47, y, s.county + ", " + states[k], 12.4, "bd")
    tx(314, y, int(s.npair), 12, "rg", ink, "r")
    for x, v in [
        (443, f"{s.median_road:.1f} mi"),
        (592, f"+{s.median_extra:.1f} mi"),
        (756, f"{s.median_ratio:.2f}×"),
        (975, f"+{s.p90_extra:.1f} mi"),
    ]:
        tx(x, y, v, 12.4, "bd" if x in (592, 756) else "rg", sea if x in (592, 756) else ink, "r")
    book.linkRect("", f"page{2 + u}", (41, H - y - 3, 237, H - y + 17), relative=0, thickness=0)
tx(40, 405, "Which geometry fits the road distances?", 17, "bigb")
tx(984, 405, "Distance error on non-hub pairs. Smaller is better.", 11, "rg", grey, "r")
heading(
    437,
    [
        (46, "COUNTY"),
        (364, "ONE ARM PER CENTER"),
        (529, "CORRIDOR"),
        (753, "BEST RADIAL FIT"),
        (971, "INTERPRETATION"),
    ],
)
verdict = [
    "Three arms",
    "Hub-sensitive",
    "Grid with shortcuts",
    "Two-way corridor",
    "Weak fit, few centers",
]
for u, k in enumerate(keys):
    s = S.loc[k]
    y = 466 + 29 * u
    if u % 2 == 0:
        box(40, y - 18, 944, 27, off)
    tx(47, y, s.county, 12.2, "bd")
    for x, v in [(364, s.pure), (529, s.corridor), (753, s.starerror)]:
        tagbar(x - 150, y, v, 0.65, 85, sea if x == 753 else "#819AA6")
        tx(x, y, pc(v), 12, "bd" if x == 753 else "rg", sea if x == 753 else ink, "r")
    tx(971, y, verdict[u], 11.9, "bd", ink, "r")
wrap(
    40,
    614,
    945,
    "Each fit keeps measured distances to the reference hub. A corridor allows two opposite arms. The radial fit allows any number of shared arms. Error is total absolute distance error divided by actual road miles. Even after searching all road nodes for a better hub, forcing a separate arm for each of the same outlying centers still overstates total miles by roughly 20–34% across these counties.",
    11.35,
    15,
    "rg",
    grey,
    4,
)
footer()
titles = {
    "A": "Woodward has three plausible arms",
    "B": "Montgomery depends on the hub choice",
    "C": "Sanilac offers multiple ways around town",
    "D": "Tillamook follows a coastal corridor",
    "E": "Esmeralda depends on which roads count",
}
sub = {
    "A": "The west, east and southeast groups fit better than one straight corridor. Shortcuts remain between arms.",
    "B": "A model centered on New Florence fits better than one centered on Montgomery City.",
    "C": "The road grid can add miles without forcing a trip through Sandusky.",
    "D": "A north–south axis captures most distances. Side roads explain the remaining error.",
    "E": "Goldfield is a weak common hub for these four outlying centers. Unpaved roads materially change the comparison.",
}
detail = {
    "A": "The two Woodward fringe clusters are close across the map. Their shortest road trip is 2.29 times the direct distance, yet it can bypass the one-mile hub disk. The three-arm fit still cuts the corridor error by 9.0 percentage points.",
    "B": "These southern clusters can connect in 5.2 miles. Forcing a trip through Montgomery City adds 37.0 miles. The fitted model groups the two on the same arm. Moving the hub changes the overall fit substantially.",
    "C": "The route via Sandusky is almost the same length as the shortest road route. Blocking the one-mile hub disk leaves this pair’s mileage unchanged. A near-equal distance does not establish a required hub crossing.",
    "D": "Netarts and Garibaldi are close across the bay. The road trip is nearly twice their direct distance. Avoiding the one-mile disk around Tillamook raises it to 23.7 miles. Other pairs on the same coast share long stretches of road.",
    "E": "The shortest route uses 36.9 miles marked as loose surface. Charging twice the cost per loose-surface mile selects a 61.0-mile route. Neither figure establishes that a passenger shuttle can operate on the route.",
}
for u, k in enumerate(keys):
    s = S.loc[k]
    cl, p = ids(k)
    a, b = samples[k]
    v = p[(p.i == a) & (p.j == b)].iloc[0]
    header(u + 2, f"{k}    /    {s.county} County, {states[k]}", titles[k], sub[k])
    book.drawImage(str(T / f"{k}-map.png"), 40, H - 124 - 480, 532, 480)
    for x, color, label in [
        (41, sea, "Hub routes"),
        (173, gold, "Selected route"),
        (326, ink, "Direct line"),
    ]:
        if x == 326:
            book.setDash(3, 2)
        rule(x, 625, 22, color, 2)
        book.setDash()
        tx(x + 28, 629, label, 10.5, "bd", ink)
    tx(570, 629, "Gray dots = source sites", 9.4, "rg", grey, "r")
    tx(
        40,
        651,
        "The map shows one direction. All table distances average both directions.",
        10.3,
        "rg",
        grey,
    )
    x = 596
    tx(x, 141, "REFERENCE HUB", 9.8, "bd", sea)
    tx(x, 164, s.hub, 16, "bigb")
    tx(981, 141, "BEST RADIAL ERROR", 9.8, "bd", sea, "r")
    tx(981, 164, pc(s.starerror), 17, "bigb", sea, "r")
    rule(x, 180, 386)
    for xx, hdr in [(x, "ID"), (625, "CLUSTER LABEL"), (855, "ARM"), (982, "HUB MILES")]:
        tx(xx, 199, hdr, 9.4, "bd", grey, "l" if xx <= 625 else "r")
    for j, (_, z) in enumerate(cl.iterrows()):
        yy = 221 + j * 19
        if z.is_hub:
            box(x - 2, yy - 13, 389, 18, pale)
        color = sea if z.is_hub else gold if z.id in (a, b) else ink
        tx(x + 1, yy, z.id, 10.7, "bd", color)
        tx(625, yy, z.place, 11, "bd" if z.is_hub or z.id in (a, b) else "rg", color)
        tx(855, yy, "Hub" if z.is_hub else z.spoke, 10.8, "bd", color, "r")
        tx(982, yy, "—" if z.is_hub else f"{z.radius_mi:.1f}", 11, "rg", color, "r")
    if k == "E":
        wrap(
            x,
            337,
            381,
            "The five selected clusters contain 921 of 1,589 mapped buildings. The southern site and the Tonopah fringe have fewer than 50 each. These labels locate clusters and do not imply service demand.",
            11,
            15,
            "rg",
            grey,
            5,
        )
    rule(x, 410, 386)
    tx(x, 434, f"{a}   /   {b}     {v.origin} to {v.destination}", 13.5, "bd", gold, "l", 390)
    for xx, top, num in [
        (x, "DIRECT", v.air_mi),
        (x + 126, "ROAD", v.road_mi),
        (x + 253, "VIA HUB", v.via_hub_mi),
    ]:
        tx(xx, 458, top, 9.3, "bd", grey)
        tx(xx, 480, f"{num:.1f} mi", 15.3, "bd", gold if top == "ROAD" else ink)
    wrap(x, 509, 383, detail[k], 11.75, 16, "rg", ink, 6)
    rule(x, 605, 386)
    wrap(
        x,
        626,
        384,
        f"The via-hub and shortest distances agree within 10% for {int(s.paired90)} of {int(s.satpairs)} non-hub pairs. Avoiding the one-mile hub disk adds at least 10% for {int(p.sensitive_one.sum())} of {int(s.satpairs)}.",
        11.3,
        15,
        "bd",
        sea,
        3,
    )
    footer()
header(
    7,
    "Robustness    /    Access and alternative routes",
    "What happens if vehicles avoid the hub?",
    "For each pair outside the hub, remove every road segment touching the chosen disk and rerun the shortest path in both directions.",
)
tx(40, 154, "Pairs with at least 10% more road miles after the closure", 17, "bigb")
heading(
    185,
    [
        (45, "COUNTY"),
        (307, "PAIRS"),
        (458, "0.5 MI DISK"),
        (581, "1 MI DISK"),
        (703, "2 MI DISK"),
        (975, "CLOSE TO VIA-HUB DISTANCE"),
    ],
)
for u, k in enumerate(keys):
    s = S.loc[k]
    cl, p = ids(k)
    y = 215 + 29 * u
    if u % 2 == 0:
        box(40, y - 18, 944, 27, off)
    tx(46, y, s.county, 12, "bd")
    for x, v in [
        (307, int(s.satpairs)),
        (458, int(p.sensitive_half.sum())),
        (581, int(p.sensitive_one.sum())),
        (703, int(p.sensitive_two.sum())),
        (975, str(int(s.paired90)) + " / " + str(int(s.satpairs))),
    ]:
        tx(x, y, v, 12.1, "bd" if x == 581 else "rg", sea if x == 581 else ink, "r")
wrap(
    42,
    365,
    935,
    "All pairs remained connected. The last column counts pairs whose shortest distance is at least 90% of the distance via the hub before closure. This measures similarity in mileage. The closure columns test whether a comparable bypass exists. Disk radii are sensitivity settings.",
    11.4,
    15,
    "rg",
    grey,
    3,
)
tx(40, 432, "Does the radial fit survive changes in geography?", 17, "bigb")
heading(
    463,
    [
        (46, "COUNTY"),
        (296, "MAIN ERROR"),
        (466, "OTHER CLUSTER SCALES"),
        (622, "OTHER SITES"),
        (762, "ROAD / AIR"),
        (975, "LOOSE SURFACE PENALTY"),
    ],
    sz=9.5,
)
for u, k in enumerate(keys):
    s = S.loc[k]
    a = A.loc[k]
    y = 491 + 27 * u
    z = Z[(Z.code == k) & (Z.cap == 10)].starerror.dropna()
    if u % 2 == 0:
        box(40, y - 17, 944, 25, off)
    tx(46, y, s.county, 11.8, "bd")
    for x, v in [
        (296, pc(s.starerror)),
        (466, pc(z.min()) + " – " + pc(z.max()) if len(z) > 1 else pc(z.iloc[0]) + " only"),
        (622, pc(s.check_fit)),
        (762, f"{s.median_ratio:.2f}×"),
        (975, f"{a.loosefactor_median:.2f}×"),
    ]:
        tx(x, y, v, 11.6, "bd" if x == 296 else "rg", ink, "r")
wrap(
    42,
    631,
    936,
    "Other scales use tighter and looser cluster definitions. Esmeralda has too few centers for the tighter test. Other sites keep each fitted arm and replace centers with sampled locations. The last two columns compare median road / air before and after doubling the routing cost of tagged loose surfaces. Reported distances remain physical miles.",
    10.8,
    14,
    "rg",
    grey,
    3,
)
footer()
header(
    8,
    "Study design    /    Interpretation",
    "From mapped locations to a road test",
    "A comparison of selected cluster centers under hypothetical hub locations. These are modeled road miles, not observed passenger trips.",
)


def prose(x, y, title, body):
    tx(x, y, title, 14.5, "bigb", sea)
    return wrap(x, y + 23, 445, body, 11.2, 15.2, "rg", ink) + 15


y = 145
y = prose(
    40,
    y,
    "1   Define the centers",
    "The existing point maps use USDOT National Address Database coordinates in Woodward and Tillamook, and Overture building footprints in the other three counties. These locations can include nonresidential structures. Counts describe mapped sites. Each pair of centers has equal weight.",
)
y = prose(
    40,
    y,
    "2   Keep distinct concentrations",
    "DBSCAN uses a 450 m radius and 20 sites per neighborhood. Retain groups of at least 40 sites. Visit them in descending size, keeping up to ten centers at least 5 km apart. A center is the site nearest the coordinate-wise median, snapped to a road node on the largest strongly connected component. The largest snap is 161 m or less. Place names are geographic labels.",
)
y = prose(
    40,
    y,
    "3   Route on mapped roads",
    "Use shared OpenStreetMap node IDs and sum geodesic segment lengths. Include major through roads, residential and unclassified roads. Exclude tracks, service roads and explicit restricted access. Apply ordinary one-way tags. Turn restrictions, gates, live conditions and vehicle limits are outside this model. Some roads have no surface tag.",
)
y = prose(
    40,
    y,
    "4   Check the edges of the map",
    "Routes may cross county lines. A lower bound on a path leaving the downloaded rectangle combines travel to the first exterior node, direct distance to the last exterior node and road travel back in. No such path can improve these center-pair distances within the selected road classes.",
)
print("left end", y)
y = 145
y = prose(
    526,
    y,
    "5   Measure two different detours",
    "Road / air divides mean two-way road miles by straight-line geodesic miles at the same snapped endpoints. Extra miles are the difference. Via-hub miles sum both radial distances. Only non-hub pairs test the star, since any route ending at the hub fits automatically.",
)
y = prose(
    526,
    y,
    "6   Fit a star or a corridor",
    "Keep the measured road distance of each center to the reference hub. Centers on different arms have predicted distance equal to the sum of their radii. Centers on one arm have predicted distance equal to the absolute difference. Enumerate every assignment, minimizing total absolute error. A corridor allows up to two arms. A good distance fit does not prove a unique path or a tree topology.",
)
y = prose(
    526,
    y,
    "7   Vary the assumptions",
    "Refit with 350 m / 25 sites and 600 m / 15 sites at the same hub. Separately sample 12 sites per cluster within 500 m of a road node, omitting the representative node. Recheck the main fit using all cross-site combinations and the same arms. The surface test charges twice per mile on tagged gravel, dirt and similar surfaces. Untagged roads receive no penalty.",
)
y = prose(
    526,
    y,
    "8   Scope of inference",
    "The five counties were chosen as contrasting residential patterns. The study estimates no nationwide prevalence. It cannot establish that partitioning improves total passenger time. That comparison also depends on arrivals, batch formation, vehicle availability and the order of drop-offs.",
)
print("right end", y)
wrap(
    40,
    590,
    937,
    "The five reference hubs are named town centers chosen for comparison, not observed shuttle depots. Clusters and arm assignments are fitted separately. A route can cross any district boundary. OSM has no surface label on 56% of routed miles in Woodward and 63% in Montgomery, so the surface test is partial.",
    11,
    14.8,
    "rg",
    grey,
    3,
)
tx(40, 650, "Data snapshots", 10.5, "bd", grey)
for xx, label, url in [
    (140, "OSM via Overpass  ·  15 Dec 2026 UTC", "https://www.openstreetmap.org/copyright"),
    (
        376,
        "NAD  ·  2 Dec 2026 extract",
        "https://www.transportation.gov/gis/national-address-database",
    ),
    (562, "Overture  ·  18 Nov 2026", "https://docs.overturemaps.org/guides/buildings/"),
    (
        750,
        "Census cartographic boundaries  ·  2020",
        "https://www2.census.gov/geo/tiger/GENZ2020/shp/",
    ),
]:
    tx(xx, 650, label, 10, "bd", sea)
    book.linkURL(
        url, (xx, 64, xx + pdfmetrics.stringWidth(label, "bd", 10), 82), relative=0, thickness=0
    )
footer()


def pairlist(k, x, y):
    s = S.loc[k]
    cl, p = ids(k)
    tx(x, y, f"{s.county}, {states[k]}", 15, "bigb")
    tx(x + 453, y, f"{int(s.npair)} PAIRS    /    MAP {keys.index(k) + 2}", 9.8, "bd", grey, "r")
    for dx, t in [
        (0, "IDs"),
        (109, "Air"),
        (169, "Road"),
        (232, "Extra"),
        (302, "Road / air"),
        (375, "Via hub"),
        (454, "Avoid hub"),
    ]:
        tx(x + dx, y + 21, t, 9.6, "bd", grey, "r" if dx else "l")
    for z, (_, row) in enumerate(p.iterrows()):
        base = y + 37 + z * 10.66
        if (z // 3) % 2 == 0:
            box(x - 2, base - 8.5, 460, 10.66, off)
        if (row.i, row.j) == samples[k]:
            box(x - 2, base - 8.5, 460, 10.66, warm)
        tx(x, base, f"{int(row.i)}–{int(row.j)}", 9.35, "bd", ink)
        for dx, v in [
            (109, row.air_mi),
            (169, row.road_mi),
            (232, row.extra_mi),
            (302, row.stretch),
            (375, row.via_hub_mi),
            (454, row.avoid_one_mile_hub_mi),
        ]:
            text1 = (
                "—"
                if pd.isna(v) or (row.hub_pair and dx == 375)
                else (f"{v:.2f}×" if dx == 302 else f"{v:.1f}")
            )
            tx(
                x + dx,
                base,
                text1,
                9.5,
                "bd" if dx == 169 else "rg",
                sea if dx == 169 else grey if dx in [375, 454] else ink,
                "r",
            )


for i, (a, b) in enumerate([("A", "B"), ("C", "D"), ("E", None)]):
    header(
        9 + i,
        "Distance tables    /    " + str(i + 1) + " of 3",
        f"Pair distances in miles   /   {S.loc[a].county}"
        + (" and " + S.loc[b].county if b else ""),
        "IDs refer to each county map. Orange rows match the highlighted routes. A dash marks a pair with the hub as an endpoint.",
    )
    pairlist(a, 40, 135)
    if b:
        pairlist(b, 528, 135)
    else:
        tx(40, 325, "Surface sensitivity in Esmeralda", 16, "bigb")
        wrap(
            40,
            354,
            453,
            "The ten baseline routes all include at least some road tagged with a loose surface. Most of the effect is concentrated in the western part of the network. Doubling the routing cost of these segments increases the median detour from 7.6 to 13.8 miles.",
            12.1,
            17,
            "rg",
            ink,
            5,
        )
        for dx, t in [
            (0, "IDs"),
            (167, "Shortest road"),
            (299, "Loose miles"),
            (442, "Penalty route"),
        ]:
            tx(40 + dx, 448, t, 10, "bd", grey, "l" if dx == 0 else "r")
        for j, (_, r) in enumerate(D[D.code == "E"].iterrows()):
            y = 469 + j * 17
            if j % 2 == 0:
                box(40, y - 12, 449, 16, off)
            tx(41, y, f"{int(r.i)}–{int(r.j)}", 10.7, "bd")
            for dx, v in [
                (167, r.road_mi),
                (299, r.known_loose_mi),
                (442, r.road_mi_penalized_loose),
            ]:
                tx(40 + dx, y, f"{v:.2f}", 10.5, "rg", ink, "r")
        tx(529, 135, "What if the hub moves?", 15, "bigb")
        wrap(
            529,
            163,
            452,
            "Each selected center takes a turn as the hub. To compare hubs on identical pairs, this table includes pairs touching the hub. Their error is zero by definition, so percentages here are lower than in the main comparison.",
            11.7,
            16,
            "rg",
            ink,
            5,
        )
        for xx, t in [(529, "COUNTY"), (745, "REFERENCE"), (878, "BEST CENTER"), (984, "BEST FIT")]:
            tx(xx, 253, t, 9.6, "bd", grey, "l" if xx == 529 else "r")
        for j, k in enumerate(keys):
            a0 = A.loc[k]
            yy = 280 + 27 * j
            if j % 2 == 0:
                box(526, yy - 17, 462, 25, off)
            tx(529, yy, a0.county, 11.1, "bd")
            for xx, val in [
                (745, pc(a0.ref_same_err)),
                (878, a0.best_same_panel),
                (984, pc(a0.best_same_err)),
            ]:
                tx(xx, yy, val, 11.1, "bd" if xx == 984 else "rg", sea if xx == 984 else ink, "r")
        wrap(
            529,
            433,
            449,
            "Woodward remains the best anchor among its selected centers. In Montgomery County, New Florence substantially improves the fit. The best geometric center need not be the best site for a transit depot.",
            12,
            17,
            "rg",
            ink,
            5,
        )
        tx(529, 523, "A modeling implication", 15, "bigb")
        wrap(
            529,
            551,
            449,
            "A shared arm can make travel between two towns much shorter than a return through the hub. Forcing every cluster onto its own arm would overstate the mileage of mixed trips and could overstate the benefit of local batching.",
            12,
            17,
            "rg",
            ink,
            5,
        )
    tx(
        40,
        664,
        "Extra = road minus air. Via hub forces a visit to the exact hub. Avoid hub removes roads within one mile of the hub. Figures are rounded independently.",
        10.3,
        "rg",
        grey,
    )
    footer()
book.save()
