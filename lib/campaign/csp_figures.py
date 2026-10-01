"""The six figures of plan v4 section 9.1, from analysis/results.json.

Reuses the v3.2 palette, rcParams and map drawing (lib.campaign.figures).
Colour follows the arm, not its rank; text stays in ink colours; missing or
non-admissible entries are drawn as marked gaps, never dropped.
"""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

from lib.campaign.figures import INK, INK2, SERIES, SURF, _draw_partition, plt

ARCH = [("U_Q", "one-district count"), ("O_Q^K1234", "count, K≤4"), ("U_C", "one-district recurring"),
        ("O_C^K1234", "common recurring, K≤4"), ("O_D^K1234", "joint recurring, K≤4"),
        ("X_Q^K1234", "Carlsson count"), ("X_R^K1234", "Carlsson recurring"), ("X_1", "Carlsson 1 veh/territory")]
ARCH_COLOR = {"O_Q^K1234": SERIES[3], "O_C^K1234": SERIES[2], "O_D^K1234": SERIES[0],
              "X_Q^K1234": "#8a8984", "X_R^K1234": "#7a5cc7", "U_Q": SERIES[1], "U_C": SERIES[2],
              "X_1": "#8a8984"}
# drawn largest first, so a design chosen by several architectures shows as nested rings
TRADE = [("U_C", "one-district recurring", 110), ("O_D^K1234", "joint recurring, K≤4", 55),
         ("X_R^K1234", "Carlsson recurring", 18), ("U_Q", "one-district count", 110),
         ("O_Q^K1234", "count, K≤4", 55), ("X_Q^K1234", "Carlsson count", 18)]
STATUS_COLOR = {"selected/test-pass": "#1baf7a", "selected/test-violation": "#eda100",
                "insufficient service evidence": "#b9b8b4", "none": "#d03b3b"}
PAIRS = [f"{m}/{w}" for m in (15, 20, 30) for w in (5, 10, 15)]
CORE = [f"core__{p}__L{L}" for p in ("uniform", "near", "far", "pittsburgh") for L in (25, 50, 100)]


def _short(rid):
    return (rid.replace("core__", "").replace("control__", "").replace("__L", " Λ")
            .replace("pittsburgh", "PGH").replace("uniform-center", "uniform ctr")
            .replace("PGH-area", "PGH area"))


def _rows(res):
    by = {}
    for r in res["main"]:
        by[(r["regime"], r["arm"], r["limits"])] = r
    return by


def fig1_maps(res, out):
    from lib.campaign.csp_regime import make_instance
    by = _rows(res)
    cells = [("uniform", 25, 4), ("uniform", 100, 4), ("far", 25, 4), ("far", 100, 4),
             ("pittsburgh", 25, 3), ("pittsburgh", 100, 3)]
    fig, axes = plt.subplots(len(cells), 3, figsize=(10.5, 3.3 * len(cells)), squeeze=False)
    for i, (name, L, k) in enumerate(cells):
        rid = f"core__{name}__L{L}"
        spec = {"kind": "pittsburgh"} if name == "pittsburgh" else {"kind": "grid", "n": 5, "profile": name}
        inst = make_instance(spec)
        for j, arm in enumerate(("A", "B", "D")):
            ax = axes[i, j]
            r = by.get((rid, f"{arm}@k{k}", "20/10"))
            if r is None or r.get("provider_cost") is None:
                ax.text(0.5, 0.5, f"{arm}: {r['status'] if r else 'not run'}", ha="center", va="center",
                        transform=ax.transAxes, color=INK2, fontsize=8)
                ax.set_axis_off()
                continue
            c_h = [None if c is None else c / 60.0 for c in r["headways_min"]]
            title = {"A": "A: common schedule", "B": "B: A's districts, own headways",
                     "D": "D: joint"}[arm]
            _draw_partition(ax, inst, r["labels"], c_h, r["V"],
                            f"{_short(rid)} k{k}  {title}\n{r['provider_cost']:.1f}/h on test, {r['status'].split('/')[-1]}")
    fig.suptitle("A, B and D designs at 20/10 in the six audit cells (baseline selections)", x=0.01,
                 ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _con(res, key):
    out = {}
    for r in res["contrasts"][key]:
        out[(r["regime"], r["contrast"], r["limits"])] = r
    return out


def fig2_gains(res, out):
    rq1 = _con(res, "RQ1")
    rows = [(rid, k) for rid in CORE for k in (2, 3, 4)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.26 * len(rows) + 1.6),
                                 gridspec_kw={"width_ratios": [1.1, 1.4]})
    y = np.arange(len(rows))
    for off, (name, col) in zip((-0.18, 0.18), (("A-B", SERIES[2]), ("B-D", SERIES[0]))):
        for yi, (rid, k) in zip(y, rows):
            r = rq1.get((rid, f"{name} k{k}", "20/10"))
            if r is None or r.get("pct") is None:
                a1.plot(0, yi + off, marker="x", color=INK2, markersize=4)
                continue
            a1.plot([r["pct_lo"], r["pct_hi"]], [yi + off] * 2, color=col, linewidth=1.6)
            a1.plot(r["pct"], yi + off, "o", color=col, markersize=4,
                    markerfacecolor=col if r["status"] == "admissible" else "white")
    a1.set_yticks(y, [f"{_short(rid)} k{k}" for rid, k in rows], fontsize=7)
    a1.invert_yaxis()
    a1.axvline(0, color=INK2, linewidth=0.8)
    a1.set_xlabel("% of A's test provider cost (95% pointwise)")
    a1.set_title("A−B (green) and B−D (blue) at 20/10\nhollow: a component fails on test; ×: missing", fontsize=9, loc="left")
    M = np.full((len(rows), len(PAIRS)), np.nan)
    for i, (rid, k) in enumerate(rows):
        for j, t in enumerate(PAIRS):
            r = rq1.get((rid, f"B-D k{k}", t))
            if r is not None and r.get("pct") is not None and r["status"] == "admissible":
                M[i, j] = r["pct"]
    vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
    im = a2.imshow(M, aspect="auto", cmap="PuOr", vmin=-vmax, vmax=vmax)
    for i in range(len(rows)):
        for j in range(len(PAIRS)):
            if not np.isfinite(M[i, j]):
                a2.text(j, i, "×", ha="center", va="center", color=INK2, fontsize=6)
    a2.set_xticks(range(len(PAIRS)), PAIRS, rotation=45, fontsize=7)
    a2.set_yticks(range(len(rows)), [f"{_short(rid)} k{k}" for rid, k in rows], fontsize=7)
    a2.grid(False)
    a2.set_title("B−D, % of A, every service pair (× missing or non-admissible)", fontsize=9, loc="left")
    fig.colorbar(im, ax=a2, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def fig3_interactions(res, out):
    d = _con(res, "RQ2a")
    b = _con(res, "RQ2b")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 9))
    rows = [(rid, k) for rid in CORE for k in (2, 3, 4)]
    for yi, (rid, k) in enumerate(rows):
        r = d.get((rid, f"I_diff k{k}", "20/10"))
        if r is None or r.get("pct") is None:
            a1.plot(0, yi, "x", color=INK2, markersize=4)
            continue
        a1.plot([r["pct_lo"], r["pct_hi"]], [yi, yi], color=SERIES[0], linewidth=1.6)
        a1.plot(r["pct"], yi, "o", color=SERIES[0], markersize=4,
                markerfacecolor=SERIES[0] if r["status"] == "admissible" else "white")
    a1.set_yticks(range(len(rows)), [f"{_short(rid)} k{k}" for rid, k in rows], fontsize=7)
    a1.invert_yaxis()
    a1.axvline(0, color=INK2, linewidth=0.8)
    a1.set_xlabel("I_diff, % of R_C (95% pointwise)")
    a1.set_title("Timing × boundary interaction at 20/10\npositive: differentiation adds to the partition gain",
                 fontsize=9, loc="left")
    for yi, rid in enumerate(CORE):
        for off, (K, col) in zip((-0.15, 0.15), (("1234", SERIES[0]), ("12", SERIES[2]))):
            r = b.get((rid, f"I_rule K{K}", "20/10"))
            if r is None or r.get("pct") is None:
                a2.plot(0, yi + off, "x", color=INK2, markersize=5)
                continue
            a2.plot([r["pct_lo"], r["pct_hi"]], [yi + off] * 2, color=col, linewidth=1.6)
            a2.plot(r["pct"], yi + off, "o", color=col, markersize=4,
                    markerfacecolor=col if r["status"] == "admissible" else "white")
    a2.set_yticks(range(len(CORE)), [_short(r) for r in CORE], fontsize=8)
    a2.invert_yaxis()
    a2.axvline(0, color=INK2, linewidth=0.8)
    a2.set_xlabel("I_rule, % of U_Q (95% pointwise)")
    a2.set_title("Districting × dispatch at 20/10 (blue K≤4, green K≤2)\npositive: districting favours recurring",
                 fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def fig4_attainability(res, out):
    by = _rows(res)
    arms = [a for a, _ in ARCH]
    rows = [(rid, a) for rid in CORE for a in arms]
    codes = {"selected/test-pass": 0, "selected/test-violation": 1, "insufficient service evidence": 2}
    M = np.full((len(rows), len(PAIRS)), 3.0)
    for i, (rid, a) in enumerate(rows):
        for j, t in enumerate(PAIRS):
            r = by.get((rid, a, t))
            if r is not None:
                M[i, j] = codes.get(r.get("status"), 3)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([STATUS_COLOR["selected/test-pass"], STATUS_COLOR["selected/test-violation"],
                           STATUS_COLOR["insufficient service evidence"], STATUS_COLOR["none"]])
    ex = res.get("exact3") or []
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.13 * len(rows) + 2),
                             gridspec_kw={"width_ratios": [1.3, 1]})
    a1 = axes[0]
    a1.imshow(M, aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    a1.set_xticks(range(len(PAIRS)), PAIRS, rotation=45, fontsize=7)
    a1.set_yticks(range(len(rows)), [f"{_short(rid)}  {dict(ARCH)[a]}" for rid, a in rows], fontsize=5.5)
    a1.grid(False)
    for i in range(0, len(rows), len(arms)):
        a1.axhline(i - 0.5, color="white", linewidth=1.5)
    a1.set_title("Selected on validation, then: green pass on test, amber violation,\ngrey insufficient evidence, red no admissible candidate",
                 fontsize=9, loc="left")
    a2 = axes[1]
    if ex:
        keys = sorted({(r["profile"], r["Lambda"], r["k"], r["budget"]) for r in ex})
        cls = {"both": 0, "D only": 1, "C only": 2, "neither": 3}
        E = np.full((len(keys), len(PAIRS)), np.nan)
        for r in ex:
            i = keys.index((r["profile"], r["Lambda"], r["k"], r["budget"]))
            j = PAIRS.index(r["limits"])
            c = r["C"]["design_status"] == "attainable"
            d = r["D"]["design_status"] == "attainable"
            E[i, j] = cls["both" if c and d else "D only" if d else "C only" if c else "neither"]
        cm2 = ListedColormap(["#86b6ef", "#0ca30c", "#eda100", "#d03b3b"])
        a2.imshow(E, aspect="auto", cmap=cm2, vmin=-0.5, vmax=3.5, interpolation="nearest")
        a2.set_yticks(range(len(keys)), [f"3×3 {p} Λ{L:g} k{k} fleet≤{b}" for p, L, k, b in keys], fontsize=6)
        a2.set_xticks(range(len(PAIRS)), PAIRS, rotation=45, fontsize=7)
        a2.grid(False)
        a2.set_title("Exact 3×3, design demand: blue both C and D attainable,\ngreen only D (joint), amber only C, red neither",
                     fontsize=9, loc="left")
    else:
        a2.set_axis_off()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def fig5_tradeoffs(res, out, xkey="mean_wait_min", xlabel="mean wait (min)"):
    by = defaultdict(list)
    for r in res["main"]:
        if r["arm"] in dict((a, 1) for a, _, _ in TRADE) and r.get("provider_cost") is not None \
                and r["regime"] in CORE:
            by[(r["regime"], r["arm"])].append(r)
    regions = ("uniform", "near", "far", "pittsburgh")
    fig, axes = plt.subplots(len(regions), 3, figsize=(12, 3.0 * len(regions)), squeeze=False)
    for i, reg in enumerate(regions):
        for j, L in enumerate((25, 50, 100)):
            ax = axes[i, j]
            rid = f"core__{reg}__L{L}"
            for z, (a, name, size) in enumerate(TRADE):
                pts = {}
                for r in by.get((rid, a), []):
                    key = (tuple(r["labels"]), tuple(r["headways_min"]), tuple(r["V"]))
                    pts[key] = (r[xkey], r["provider_cost"], r["status"])
                if not pts:
                    continue
                xs = np.array([p[0] for p in pts.values()])
                ys = np.array([p[1] for p in pts.values()])
                ok = np.array([p[2] == "selected/test-pass" for p in pts.values()])
                ax.scatter(xs[ok], ys[ok], s=size, color=ARCH_COLOR[a], label=name, zorder=3 + z,
                           edgecolor="white", linewidth=0.8)
                ax.scatter(xs[~ok], ys[~ok], s=size, facecolor="white", edgecolor=ARCH_COLOR[a],
                           linewidth=1.2, zorder=3 + z)
            ax.set_title(f"{_short(rid)}", fontsize=9, loc="left")
            ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel("provider cost per hour")
    h, l = axes[0, 0].get_legend_handles_labels()
    seen = {}
    for a in axes.ravel():
        for hh, ll in zip(*a.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Validation-frozen designs across the nine service pairs, test cost against {xlabel}\n"
                 "(filled: passes its pair on test; hollow: violates; nested rings: one design chosen by several "
                 "architectures). Observed candidates, not a Pareto frontier.",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out, dpi=180)
    plt.close(fig)


def fig6_controls(res, out):
    by = _rows(res)
    pairs = [("core__uniform__L{L}", "control__uniform-center__L{L}", "uniform: corner vs central depot"),
             ("core__pittsburgh__L{L}", "control__pittsburgh-area__L{L}", "PGH: population vs area density")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for i, (a_t, b_t, title) in enumerate(pairs):
        ax = axes[i, 0]
        xs = np.arange(3)
        for off, arm, col in ((-0.2, "O_D^K1234", SERIES[0]), (0.2, "O_Q^K1234", SERIES[1])):
            for side, fill in ((a_t, True), (b_t, False)):
                vals = []
                for L in (25, 50, 100):
                    r = by.get((side.format(L=L), arm, "20/10"))
                    vals.append(np.nan if r is None or r.get("provider_cost") is None else r["provider_cost"])
                ax.bar(xs + off + (0 if fill else 0.09), vals, width=0.09, color=col if fill else "white",
                       edgecolor=col, label=f"{arm} {'core' if fill else 'control'}")
        ax.set_xticks(xs, ["Λ 25", "Λ 50", "Λ 100"])
        ax.set_ylabel("provider cost per hour (20/10)")
        ax.set_title(title, fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False)
        for j, (key, lab) in enumerate((("pax_per_departure", "riders per departure"),
                                        ("km_per_departure", "km per departure"))):
            ax = axes[i, j + 1]
            for side, fill in ((a_t, True), (b_t, False)):
                vals = []
                for L in (25, 50, 100):
                    r = by.get((side.format(L=L), "O_D^K1234", "20/10"))
                    vals.append(np.nan if r is None or r.get("route") is None else r["route"][key])
                ax.plot([25, 50, 100], vals, "o-" if fill else "o--", color=SERIES[0],
                        markerfacecolor=SERIES[0] if fill else "white", label="core" if fill else "control")
                for L, v in zip((25, 50, 100), vals):
                    r = by.get((side.format(L=L), "O_D^K1234", "20/10"))
                    if r is not None and np.isfinite(v):
                        ax.annotate(f"k{r['selected_k']}, V{r['fleet']}", (L, v), fontsize=6.5, color=INK2,
                                    xytext=(4, 5 if fill else -10), textcoords="offset points")
            ax.set_xlabel("arrival rate Λ")
            ax.set_ylabel(lab)
            ax.set_title(f"joint recurring (O_D^K), {lab}", fontsize=9, loc="left")
            ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def build_figures(root: str, res: Dict) -> List[str]:
    d = os.path.join(root, "figures")
    os.makedirs(d, exist_ok=True)
    made = []
    for name, fn in (("fig1_abd_maps.png", fig1_maps), ("fig2_rq1_gains.png", fig2_gains),
                     ("fig3_interactions.png", fig3_interactions),
                     ("fig4_attainability.png", fig4_attainability),
                     ("fig5a_cost_vs_wait.png", lambda r, o: fig5_tradeoffs(r, o)),
                     ("fig5b_cost_vs_total.png", lambda r, o: fig5_tradeoffs(r, o, "mean_total_min",
                                                                             "mean total trip (min)")),
                     ("fig6_matched_controls.png", fig6_controls)):
        p = os.path.join(d, name)
        fn(res, p)
        made.append(p)
    return made
