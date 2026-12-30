"""Draw the research brief from the included CSV tables. Requires ReportLab and pandas."""

import pandas as pd, numpy as np
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

base = Path(__file__).resolve().parent
mac = Path("/System/Library/Fonts/Supplemental")
for name, path, alt in [
    ("Reg", "Arial", "Helvetica"),
    ("Bold", "Arial Bold", "Helvetica-Bold"),
    ("Title", "Georgia", "Times-Roman"),
]:
    if (mac / (path + ".ttf")).exists():
        pdfmetrics.registerFont(TTFont(name, str(mac / (path + ".ttf"))))
    else:
        pdfmetrics.registerFont(pdfmetrics.Font(name, alt, "WinAnsiEncoding"))
c = Canvas(str(base / "geographic-cut-validation.pdf"), pagesize=(612, 792))
c.setTitle("Testing the geographic cut bound on rural roads")
ink = "#182F44"
light = "#DAE2E7"
muted = "#496170"
teal = "#08716D"
rust = "#B54027"
gold = "#CD691D"
grey = "#EFF4F5"
pal = {
    "Woodward": "#2474A3",
    "Montgomery": rust,
    "Sanilac": "#765398",
    "Tillamook": teal,
    "Esmeralda": "#B06611",
}
r = pd.read_csv(base / "results.csv").query("b>1")
s = r.query('law=="Sites"')
nets = pd.read_csv(base / "networks.csv")
q = pd.read_csv(base / "decomposition.csv")
sen = pd.read_csv(base / "sensitivity.csv")


def T(x, y, text, size=10, face="Reg", color=ink, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    width = pdfmetrics.stringWidth(str(text), face, size)
    xx = x - (0 if align == "left" else width if align == "right" else width / 2)
    assert xx >= 25 and xx + width <= 589, (text, xx + width)
    c.drawString(xx, 792 - y, str(text))


def line(x, y, x1, y1, color=light, width=0.6):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, 792 - y, x1, 792 - y1)


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, 792 - y - h, w, h, fill=1, stroke=0)


def para(y, txt, size=10.6, lead=15, color=ink, x=45, width=522):
    for row in simpleSplit(txt, "Reg", size, width):
        T(x, y, row, size, "Reg", color)
        y += lead
    return y


def header(pg, slug, title, desc):
    T(45, 36, "RURAL LAST-MILE TRANSIT    /    METHODS NOTE", 8.5, "Bold", teal)
    T(567, 36, slug.upper(), 8.5, "Bold", muted, "right")
    line(45, 46, 567, 46, ink, 0.8)
    T(45, 80, title, 22, "Title")
    assert para(105, desc, 11, 15, muted) < 150
    line(45, 745, 567, 745)
    T(45, 762, "GEOGRAPHIC CUT BOUND     /     FIVE U.S. COUNTIES", 8, "Bold", muted)
    T(567, 762, f"{pg}    /    4", 8.5, "Bold", muted, "right")


def heading(y, s):
    T(45, y, s, 12, "Bold")


def table(y, head, rows, xs, hi=(), step=24, small=10, last=False):
    box(45, y - 14, 522, 21, grey)
    for i, (x, txt) in enumerate(zip(xs, head)):
        T(x, y, txt, 9, "Bold", muted, "right" if i else "left")
    for j, row in enumerate(rows):
        k = y + step * (j + 1)
        for i, (x, txt) in enumerate(zip(xs, row)):
            em = i in hi or (last and j == len(rows) - 1)
            T(
                x,
                k,
                txt,
                small,
                "Bold" if em else "Reg",
                teal if i in hi else ink,
                "right" if i else "left",
            )
        line(45, k + 7, 567, k + 7)
    return k + 7


def pc(x):
    return f"{x:.2f}%"


def value(x):
    return f"{x:.2f}"


header(
    1,
    "Main result",
    "How tight is the geographic cut bound?",
    "At four riders per trip, the bound understates mean optimal mileage by 1.32% to 14.57% across five road networks. The equal-county mean shortfall is 6.47%.",
)
heading(155, "The shortfall grows with batch size in all five samples")
T(
    45,
    173,
    "Shortfall as a percentage of mean optimal round-trip miles, with site-weighted demand",
    9.5,
    "Reg",
    muted,
)
X = lambda b: 78 + 56 * (b - 2)
Y = lambda v: 378 - 8.6 * v
for i in range(0, 21, 5):
    T(68, Y(i) + 3, str(i) + "%", 9, "Reg", muted, "right")
    line(78, Y(i), 414, Y(i), light, 0.7)
for b in [2, 4, 6, 8]:
    T(X(b), 395, b, 9, "Bold", muted, "center")
T(245, 411, "Riders per batch", 9, "Reg", muted, "center")
for n, dt in s.groupby("county"):
    pts = [(X(a.b), Y(a.fixed_pct)) for a in dt.itertuples()]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        line(x0, y0, x1, y1, pal[n], 1.9)
    for x, y in pts:
        c.setFillColor(HexColor(pal[n]))
        c.circle(x, 792 - y, 2.75, stroke=0, fill=1)
    yy = pts[-1][1] + {"Sanilac": 4, "Woodward": -2, "Tillamook": 4, "Esmeralda": -2}.get(n, 0)
    line(418, pts[-1][1], 426, yy, pal[n], 0.65)
    T(431, yy + 3, n, 9.4, "Bold", pal[n])
    T(564, yy + 3, pc(dt.iloc[-1].fixed_pct), 9.4, "Bold", pal[n], "right")
heading(444, "Four riders per dispatch")
items = []
for z in s[s.b == 4].itertuples():
    items.append(
        [
            z.county,
            value(z.reference),
            value(z.fixed),
            value(z.miss_mi),
            pc(z.fixed_pct),
            f"{z.pct_lo:.2f}–{z.pct_hi:.2f}%",
        ]
    )
table(
    473,
    ["County", "Optimal mi", "Bound mi", "Gap mi", "Shortfall", "95% interval"],
    items,
    [51, 214, 293, 366, 447, 560],
    (4,),
    25,
)
para(
    628,
    "Every simulated batch is routed optimally on the sampled network. Mean optimal mileage is estimated over 65,536 independent batches per cell. The lower bound is integrated analytically. Intervals reflect Monte Carlo uncertainty only.",
    9.6,
    13.2,
    muted,
)
line(45, 677, 567, 677, teal, 1)
para(
    697,
    "Use the bound to screen designs. Its accuracy as a mileage estimate depends on the road network and where riders live. Address and building locations serve as demand proxies. No trip records enter this study.",
    10.5,
    14,
)
c.showPage()
header(
    2,
    "Transfer tests",
    "What changes when demand moves?",
    "Freezing the weights works well when only the batch size changes. A change in where passengers travel can make the same weights substantially less accurate.",
)
heading(156, "Mean shortfall under a change in demand or district")
para(
    175,
    "Each row averages the five county percentages equally. Fixed weights come from the full county, four riders and site-weighted demand. The refit column optimizes the same cuts for the new scenario.",
    9.8,
    13.5,
    muted,
)
items = []
for label, b, what in [
    ("Sites", 2, "Same demand"),
    ("Sites", 4, "Reference case"),
    ("Sites", 6, "Same demand"),
    ("Sites", 8, "Same demand"),
    ("Side 1", 4, "Southern district"),
    ("Side 2", 4, "Northern district"),
    ("Uniform", 4, "Uniform per road mile"),
]:
    z = r[(r.b == b) & (r.law == label)]
    items.append(
        [
            what,
            b,
            pc(z.fixed_pct.mean()),
            pc(z.refit_pct.mean()),
            f"{z.refit_gain_pp.mean():.2f} pp",
        ]
    )
table(
    225,
    ["Demand scenario", "Riders", "Fixed weights", "Refit weights", "Gain from refit"],
    items,
    [51, 249, 350, 454, 560],
    (4,),
    23,
)
para(
    412,
    "For the district test, a horizontal line near the site-weighted median divides the county. Each whole road chain is assigned by its length-weighted center. Both sides retain the same depot and can use the entire road graph. The uniform test spreads demand across all eligible county roads.",
    9.6,
    13.5,
    muted,
)
heading(481, "Adding more cuts improves the four-rider bound")
xs = [51, 207, 324, 440, 560]
z = s[s.b == 4].merge(nets, on="county")
items = [
    [t.county, f"{t.cuts_0:,}", pc(t.base_pct), f"{t.cuts_6:,}", pc(t.fixed_pct)]
    for t in z.itertuples()
]
table(510, ["County", "Base cuts", "Shortfall", "Expanded cuts", "Shortfall"], items, xs, (4,), 22)
para(
    651,
    "The base library uses depot distance, junctions and geographic coordinates. The expansion adds distance and distance-difference cuts from six road landmarks. Both libraries optimize weights at the same reference demand.",
    9.7,
    13.4,
    muted,
)
para(
    705,
    "The expansion reduces mean shortfall from 11.61% to 6.47%. This experiment measures two finite libraries. A richer family might give a tighter lower bound.",
    10.4,
    14,
)
c.showPage()
header(
    3,
    "Error analysis",
    "Where does the bound lose mileage?",
    "At four riders, about 90% of the average shortfall in an independent check comes from how the selected cuts represent road distances. Repeated crossings matter more in larger batches.",
)
heading(157, "Two sources of shortfall along the same optimal tour")
box(46, 176, 10, 10, teal)
T(62, 185, "Road distance missing from the cut metric", 9.4)
box(309, 176, 10, 10, gold)
T(326, 185, "Crossings beyond the first round trip", 9.4)
for i, (b, g) in enumerate(q.groupby("b")):
    a = g.metric_pp.mean()
    d = g.recross_pp.mean()
    y = 208 + 39 * i
    T(46, y + 13, f"{b} riders", 10, "Bold")
    box(106, y, a * 40, 19, teal)
    box(106 + a * 40, y, d * 40, 19, gold)
    T(106 + a * 20, y + 13, value(a), 9.4, "Bold", "#FFFFFF", "center")
    if d > 0.01:
        T(106 + 40 * a + 20 * d, y + 13, value(d), 8.8, "Bold", "#FFFFFF", "center")
    T(114 + (a + d) * 40, y + 13, pc(a + d), 9.5, "Bold")
para(
    328,
    "Bars show percentage points of optimal mileage, averaged equally across counties. A separate sample of 16,384 batches per county and batch size explains small differences from page 1.",
    9.5,
    13.5,
    muted,
)
heading(382, "The two steps in the lower-bound argument")
para(
    403,
    "1. For each leg of the optimal trip, add up the weights of the cuts separating its endpoints. The edge constraints keep this sum at or below the road distance. The first loss is the total unrepresented distance across legs.",
    10.3,
    14.4,
)
para(
    460,
    "2. A route that visits a cut must cross it at least twice. The formula charges exactly two crossings. If the optimal order returns to the same side several times, the excess is the second loss. With two riders and the depot, every hit cut is crossed exactly twice in the stop sequence.",
    10.3,
    14.4,
)
heading(527, "Contribution to the gap at four riders")
items = [
    [z.county, f"{z.metric_pp:.2f} pp", f"{z.recross_pp:.2f} pp", pc(z.metric_pp + z.recross_pp)]
    for z in q[q.b == 4].itertuples()
]
table(
    556,
    ["County", "Distance loss", "Extra crossings", "Total shortfall"],
    items,
    [51, 294, 426, 560],
    (3,),
    22,
)
para(
    697,
    "The split can depend on which optimal order is used when several are tied. The combined gap is invariant. We verified both inequalities for each of the 245,760 diagnostic batches.",
    9.9,
    14,
    muted,
)
c.showPage()
header(
    4,
    "Methods and limits",
    "What the experiment covers",
    "Continuous destinations lie on real road segments, including roads on cycles. Vehicles travel from one illustrative depot and return after visiting all destinations in the batch.",
)
heading(154, "County inputs and sensitivity to one-way roads")
para(
    174,
    "Main results use only two-way links on the depot component. The alternative treats one-way links as traversable in both directions and rebuilds the graph, site assignment and cuts. Both are symmetric models.",
    9.6,
    13,
    muted,
)
items = []
for i, z in nets.iterrows():
    t = s[(s.b == 4) & (s.county == z.county)].iloc[0]
    u = sen[sen.county == z.county].iloc[0]
    items.append(
        [
            z.county,
            f"{z.accepted:,} / {z.source_sites:,}",
            f"{z.county_chains:,}",
            f"{t.reference:.1f} / {u.reference:.1f}",
            f"{t.fixed_pct:.2f} / {u.pct:.2f}",
        ]
    )
table(
    223,
    ["County", "Sites kept / total", "Chains", "Miles, main / alt.", "Gap %, main / alt."],
    items,
    [51, 238, 309, 431, 561],
    (),
    22,
    9.5,
)
para(
    361,
    "Mileage and gap use four riders and site weights. The inputs are particularly sensitive in Tillamook, where excluding one-way links leads to long detours. Neither symmetric model reproduces legal directed routing.",
    9.7,
    13.4,
    muted,
)
heading(418, "Demand, routing and the cut calculation")
para(
    438,
    "Address points in Woodward and Tillamook and building points elsewhere are assigned to their nearest eligible road within 500 m. Road chains between junctions receive mass proportional to site counts. Locations are uniform in arc length within a selected chain. Zero-site roads remain traversable.",
    10.1,
    14,
)
para(
    507,
    "We compute shortest-path distances between continuous locations using chain endpoints and the direct path on a common chain. Held–Karp dynamic programming solves each depot tour. Twice the maximum depot distance has a known mean and serves as a control variate for the simulation.",
    10.1,
    14,
)
para(
    576,
    "For each cut, the chance a batch visits it is one minus the probability all riders miss it. We integrate this probability as the boundary moves along crossing roads. Nonnegative weights maximize twice the weighted hit probability subject to a length budget on each road. No sampled tours enter that optimization.",
    10.1,
    14,
)
para(
    645,
    "Independent checks used explicit insertion of stops into the graph and exhaustive visit orders for 120 batches. Quadrature matched the analytic integrals. Empirical errors apply only to these scenarios and cut libraries. They do not bound the error of passenger waiting times or an optimized design.",
    9.7,
    13.4,
    muted,
)
line(45, 693, 567, 693)
T(
    45,
    710,
    "Roads © OpenStreetMap contributors, ODbL. Buildings © Overture Maps Foundation, ODbL, including",
    9,
    "Reg",
    muted,
)
T(
    45,
    724,
    "Microsoft and OpenStreetMap. Other inputs from USDOT NAD and U.S. Census county outlines.",
    9,
    "Reg",
    muted,
)
c.showPage()
c.save()
