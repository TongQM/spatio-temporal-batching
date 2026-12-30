"""Worst-user service of the locked v4 designs: count against recurring dispatch.

Post hoc (asked for at the Oct. 15 meeting; not a plan v4 quantity).  Reads the
per-rider test records each locked design already saved (passengers.npz), so
nothing is re-simulated and no selection changes.  Every number is on the 400
test days of the design's own regime.

Per design:
  * day-worst trip: the longest total trip (wait + ride) of any rider on a day,
    averaged over test days;
  * p99 trip: 99th percentile of total trip over all riders (inverted CDF);
  * the same two for wait, the single longest trip and wait over all days, and
    the worst fixed block's mean trip.
Intervals resample whole test days with the regime's own v4 multiplicities, so
count and recurring designs of one regime are paired.  They are pointwise 95%
percentile intervals: descriptive, not a declared family.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional

import numpy as np

from lib.campaign.stats import weighted_quantile

MODULES = ("core", "control", "arch4x", "arch24")
RECURRING = ("O_D^K1234", "U_C")
COUNT = ("O_Q^K1234", "U_Q", "O_Qb3^K1234", "O_Qb6^K1234", "O_Qb12t15^K1234", "O_Qb12t30^K1234")
# (count arm, recurring arm): the best of each class, and the one-district pair
PAIRS = [(c, "O_D^K1234") for c in COUNT if c != "U_Q"] + [("U_Q", "U_C")]
SMOOTH = ("day_worst_trip_min", "p99_trip_min", "day_worst_wait_min", "p99_wait_min", "mean_trip_min")
LEVEL = 0.95


def day_worst(values: np.ndarray, scen: np.ndarray, S: int) -> np.ndarray:
    """Largest value per test day; NaN on a day without riders."""
    out = np.full(S, -np.inf)
    np.maximum.at(out, scen, values)
    out[np.isinf(out)] = np.nan
    return out


def rider_tail(pax: Dict[str, np.ndarray], S: int, W: np.ndarray) -> Dict:
    """Point values (minutes) and day-resampled replicates of one design's tail."""
    scen = pax["scen"].astype(np.int64)
    trip = pax["total"].astype(float) * 60.0
    wait = pax["wait"].astype(float) * 60.0
    point, boot = {}, {}
    for name, v in (("trip", trip), ("wait", wait)):
        dw = day_worst(v, scen, S)
        ok = ~np.isnan(dw)
        point[f"day_worst_{name}_min"] = float(dw[ok].mean())
        boot[f"day_worst_{name}_min"] = (W[:, ok] @ dw[ok]) / W[:, ok].sum(axis=1)
        point[f"p99_{name}_min"] = float(np.quantile(v, 0.99, method="inverted_cdf"))
        boot[f"p99_{name}_min"] = weighted_quantile(v, scen, W, 0.99)
        point[f"max_{name}_min"] = float(v.max())
        point[f"days_without_riders"] = int((~ok).sum())
    n = np.bincount(scen, minlength=S).astype(float)
    point["mean_trip_min"] = float(trip.mean())
    boot["mean_trip_min"] = (W @ np.bincount(scen, weights=trip, minlength=S)) / (W @ n)
    blk = pax["block"].astype(np.int64)
    nb = np.bincount(blk)
    tb = np.bincount(blk, weights=trip)
    point["worst_block_mean_trip_min"] = float(np.max(tb[nb > 0] / nb[nb > 0]))
    point["n_riders"] = int(trip.size)
    return {"point": point, "boot": boot}


def _ci(b: np.ndarray):
    a = (1.0 - LEVEL) / 2.0
    b = b[np.isfinite(b)]
    return [float(np.quantile(b, a)), float(np.quantile(b, 1.0 - a))] if b.size else [None, None]


def regime_rows(root: str, rid: str) -> Dict:
    from lib.campaign.csp_analysis import Regime
    reg = Regime(root, rid)
    cache: Dict[str, Dict] = {}
    designs, contrasts = [], []

    def tail(p):
        if p["dk"] not in cache:
            with np.load(os.path.join(reg.dir, "test", p["dk"], "passengers.npz")) as z:
                pax = {k: z[k] for k in ("scen", "total", "wait", "block")}
            cache[p["dk"]] = rider_tail(pax, reg.S, reg.W)
        return cache[p["dk"]]

    for tag in reg.limits():
        picks = {}
        for arm in RECURRING + COUNT:
            p = reg.pick(arm, tag)
            if p is None:
                continue
            if p.get("design") is None:
                designs.append({"regime": rid, "limits": tag, "arm": arm, "status": p.get("status")})
                continue
            t = tail(p)
            m = p["test"]["metrics"]
            picks[arm] = (p, t)
            designs.append({"regime": rid, "limits": tag, "arm": arm, "status": p["status"],
                            "k": m["k"], "fleet": m["fleet"], "cost": m["provider_total_rate"],
                            "mean_wait_min": 60 * m["mean_wait_h"], "p95_wait_min": 60 * m["p95_wait_h"],
                            **t["point"], **{f"{k}_ci": _ci(t["boot"][k]) for k in SMOOTH}})
        for c, r in PAIRS:
            if c not in picks or r not in picks:
                continue
            (pc, tc), (pr, tr) = picks[c], picks[r]
            row = {"regime": rid, "limits": tag, "count": c, "recurring": r,
                   "status": "both pass on test" if pc["status"].endswith("pass") and
                   pr["status"].endswith("pass") else f"{pc['status']} | {pr['status']}",
                   "cost_diff": pc["test"]["metrics"]["provider_total_rate"] -
                   pr["test"]["metrics"]["provider_total_rate"]}
            for k in SMOOTH:
                row[k] = tc["point"][k] - tr["point"][k]
                row[f"{k}_ci"] = _ci(tc["boot"][k] - tr["boot"][k])
            contrasts.append(row)
    return {"regime": rid, "module": reg.spec["module"], "Lambda": reg.spec["Lambda"],
            "designs": designs, "contrasts": contrasts}


def build(root: str, workers: int = 6) -> Dict:
    base = os.path.join(root, "regimes")
    rids = [r for r in sorted(os.listdir(base)) if r.split("__")[0] in MODULES
            and os.path.exists(os.path.join(base, r, "result.json"))]
    with ProcessPoolExecutor(max_workers=min(workers, 8)) as ex:
        regs = list(ex.map(regime_rows, [root] * len(rids), rids))
    out = {"note": __doc__.strip(), "level": LEVEL, "regimes": regs}
    d = os.path.join(root, "analysis", "worst_user")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "worst_user.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


# ---------------------------------------------------------------------------
# report and figures
# ---------------------------------------------------------------------------

LABEL = {"O_D^K1234": "recurring, K≤4", "U_C": "one-district recurring", "O_Q^K1234": "full-batch count, K≤4",
         "U_Q": "one-district full-batch count", "O_Qb3^K1234": "count b=3, K≤4", "O_Qb6^K1234": "count b=6, K≤4",
         "O_Qb12t15^K1234": "count b=12 + 15-min timeout, K≤4",
         "O_Qb12t30^K1234": "count b=12 + 30-min timeout, K≤4"}


def _f(x, d=1):
    return "—" if x is None else f"{x:.{d}f}"


def _ci_s(c, d=1):
    return "—" if c is None or c[0] is None else f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def _sign(row, k):
    lo, hi = row[f"{k}_ci"]
    return "longer" if lo is not None and lo > 0 else ("shorter" if hi is not None and hi < 0 else "tie")


def _distinct(rows: List[Dict]) -> List[Dict]:
    """One row per distinct pair of designs (same instance, rate and horizon give identical values)."""
    seen, out = set(), []
    for x in rows:
        key = (x["count"], x["recurring"], round(x["cost_diff"], 9), round(x["mean_trip_min"], 9),
               round(x["day_worst_trip_min"], 9))
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


def report(res: Dict, root: str) -> str:
    regs = res["regimes"]
    cons = [c for r in regs for c in r["contrasts"]]
    L = ["# Worst-user service: count against recurring dispatch (plan v4 test days)", "",
         "Post hoc analysis of the locked v4 designs, from the per-rider test records they already saved: "
         "nothing is re-simulated and no selection changes. Day-worst trip is the longest total trip "
         "(wait + ride) of any rider on a test day, averaged over the 400 test days. p99 is over all riders. "
         "Intervals resample whole test days with each regime's v4 multiplicities, so the designs of one "
         "regime are paired. They are pointwise and descriptive, not a declared family.", "",
         "Contrasts are count minus recurring on the same 400 test days. Positive means count is worse "
         "for riders (longer) or costlier. Brackets are pointwise 95% day-resampling intervals.", ""]
    L += ["## Summary over every regime and service pair where both designs exist", "",
          "| Count arm | Recurring arm | Cases | Distinct design pairs, both pass | Day-worst trip longer / tie / shorter | "
          "p99 trip longer / tie / shorter | Median day-worst trip difference (min) | Median cost difference (/h) |",
          "|---|---|---:|---:|---|---|---:|---:|"]
    for c, r in PAIRS:
        rows = [x for x in cons if x["count"] == c and x["recurring"] == r]
        if not rows:
            continue
        ok = _distinct([x for x in rows if x["status"] == "both pass on test"])
        tally = lambda k: "/".join(str(sum(_sign(x, k) == s for x in ok)) for s in ("longer", "tie", "shorter"))
        L.append(f"| {LABEL[c]} | {LABEL[r]} | {len(rows)} | {len(ok)} | {tally('day_worst_trip_min')} | "
                 f"{tally('p99_trip_min')} | {_f(float(np.median([x['day_worst_trip_min'] for x in ok])) if ok else None)} | "
                 f"{_f(float(np.median([x['cost_diff'] for x in ok])) if ok else None)} |")
    L += ["", "Cases are (regime, pair) rows. Tallies and medians count only rows where both designs pass on "
          "test, and count a pair of designs once when several service pairs or a duplicate regime "
          "(arch4x at 6 h repeats core Pittsburgh) select the same two designs.", ""]
    L += ["## Contrasts", "",
          "| Regime | Pair | Count arm | Recurring arm | Status | Cost diff /h | Mean trip diff | p99 trip diff | "
          "Day-worst trip diff | Day-worst wait diff |", "|---|---|---|---|---|---:|---|---|---|---|"]
    for x in cons:
        L.append(f"| {x['regime']} | {x['limits']} | {LABEL[x['count']]} | {LABEL[x['recurring']]} | {x['status']} | "
                 f"{_f(x['cost_diff'])} | {_f(x['mean_trip_min'])} {_ci_s(x['mean_trip_min_ci'])} | "
                 f"{_f(x['p99_trip_min'])} {_ci_s(x['p99_trip_min_ci'])} | "
                 f"{_f(x['day_worst_trip_min'])} {_ci_s(x['day_worst_trip_min_ci'])} | "
                 f"{_f(x['day_worst_wait_min'])} {_ci_s(x['day_worst_wait_min_ci'])} |")
    L += ["", "## Designs", "",
          "| Regime | Pair | Arm | Status | k | Fleet | Cost /h | Mean trip | p99 trip | Day-worst trip | "
          "Longest trip | Mean wait | p99 wait | Day-worst wait | Longest wait | Worst block mean trip |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in regs:
        for d in r["designs"]:
            if "cost" not in d:
                L.append(f"| {d['regime']} | {d['limits']} | {LABEL[d['arm']]} | {d['status']} |" + " — |" * 12)
                continue
            L.append(f"| {d['regime']} | {d['limits']} | {LABEL[d['arm']]} | {d['status']} | {d['k']} | {d['fleet']} | "
                     f"{_f(d['cost'])} | {_f(d['mean_trip_min'])} | {_f(d['p99_trip_min'])} | "
                     f"{_f(d['day_worst_trip_min'])} | {_f(d['max_trip_min'])} | {_f(d['mean_wait_min'])} | "
                     f"{_f(d['p99_wait_min'])} | {_f(d['day_worst_wait_min'])} | {_f(d['max_wait_min'])} | "
                     f"{_f(d['worst_block_mean_trip_min'])} |")
    path = os.path.join(root, "analysis", "worst_user", "report.md")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    return path


def figures(res: Dict, root: str) -> List[str]:
    from lib.campaign.csp_figures import ARCH_COLOR, PAIRS as GRID
    from lib.campaign.figures import INK, INK2, plt
    d = os.path.join(root, "analysis", "worst_user")
    by = {(x["regime"], x["arm"], x["limits"]): x for r in res["regimes"] for x in r["designs"]}
    out = []
    # 1. mean trip against day-worst trip, core regimes at 100/h, every pair
    arms = ("U_C", "O_D^K1234", "O_Q^K1234")
    inst = (("uniform", "uniform grid"), ("near", "near-hotspot grid"), ("far", "far-hotspot grid"),
            ("pittsburgh", "Pittsburgh"))
    fig, axes = plt.subplots(len(inst), 2, figsize=(10, 2.5 * len(inst)), sharex=True, squeeze=False)
    x = np.arange(len(GRID))
    for i, (name, title) in enumerate(inst):
        rid = f"core__{name}__L100"
        for j, (key, ylab) in enumerate((("mean_trip_min", "mean trip (min)"),
                                         ("day_worst_trip_min", "day-worst trip (min)"))):
            ax = axes[i, j]
            for a_i, arm in enumerate(arms):
                xs, ys, lo, hi = [], [], [], []
                for g_i, g in enumerate(GRID):
                    r = by.get((rid, arm, g))
                    if r is None or "cost" not in r:
                        ax.text(g_i + (a_i - 1) * 0.22, 0.02, "×", color=ARCH_COLOR[arm], ha="center",
                                transform=ax.get_xaxis_transform(), fontsize=8)
                        continue
                    xs.append(g_i + (a_i - 1) * 0.22)
                    ys.append(r[key])
                    lo.append(r[key] - r[f"{key}_ci"][0])
                    hi.append(r[f"{key}_ci"][1] - r[key])
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=4.5, lw=1, color=ARCH_COLOR[arm],
                            label=LABEL[arm] if (i, j) == (0, 0) else None)
            ax.set_ylabel(ylab)
            ax.set_title(f"{title}, 100 riders/h", fontsize=9, color=INK, loc="left")
            ax.grid(axis="y")
    for ax in axes[-1]:
        ax.set_xticks(x)
        ax.set_xticklabels(GRID, rotation=45)
        ax.set_xlabel("service limits: mean trip / p95 wait (min)")
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.005, "× = no design passes on validation", ha="center", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    p = os.path.join(d, "worst_user_core_L100.png")
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    # 2. every dispatch family in the Pittsburgh architecture audit: mean and day-worst trip
    fams = ("U_C", "O_D^K1234", "O_Q^K1234", "O_Qb3^K1234", "O_Qb6^K1234", "O_Qb12t15^K1234", "O_Qb12t30^K1234")
    cells = [(f"arch4x__pittsburgh__L{L}", g) for L in (25, 100) for g in ("20/10", "20/15")]
    fig, axes = plt.subplots(1, len(cells), figsize=(12, 3.6), sharex=True, sharey=True, squeeze=False)
    for c_i, (rid, g) in enumerate(cells):
        ax = axes[0, c_i]
        for f_i, arm in enumerate(fams):
            r = by.get((rid, arm, g))
            if r is None or "cost" not in r:
                ax.text(0.02, f_i, "no passing design", va="center", color=INK2, fontsize=7,
                        transform=ax.get_yaxis_transform())
                continue
            col = ARCH_COLOR.get(arm, "#8a8984" if "Qb" in arm else INK2)
            ax.plot([r["mean_trip_min"], r["day_worst_trip_min"]], [f_i, f_i], color=col, lw=1.5)
            ax.plot(r["mean_trip_min"], f_i, "o", mfc="white", mec=col, ms=6, mew=1.5)
            ax.plot(r["day_worst_trip_min"], f_i, "o", color=col, ms=6)
            ax.text(r["day_worst_trip_min"] + 1, f_i, f"{r['cost']:.0f}/h", va="center", color=INK2, fontsize=7)
        L_ = rid.split("__L")[1]
        ax.set_title(f"Pittsburgh {L_}/h, limits {g}", fontsize=9, color=INK, loc="left")
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([LABEL[a] for a in fams])
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.set_xlabel("trip time (min)")
    fig.text(0.5, -0.02, "open dot = mean trip, filled dot = day-worst trip (test-day average); "
             "label = provider cost per hour", ha="center", color=INK2, fontsize=8)
    fig.tight_layout()
    p = os.path.join(d, "worst_user_pittsburgh_families.png")
    fig.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    return out
