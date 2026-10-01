"""The plan's five principal figures (section 5), as static PNGs.

Palette: the validated reference categorical order (blue, orange, aqua are the
three slots that pass every pairwise check); four-district maps carry direct
labels (headway and fleet) as the secondary encoding.  Text uses ink colours,
never series colours; one y-scale per panel.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STATUS = {"joint-only feasible": "#0ca30c", "both feasible": "#86b6ef", "none feasible": "#d03b3b"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "figure.facecolor": "white", "axes.facecolor": SURF,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


def _short(s):
    return (s.replace("_depot-sw", "").replace("grid5_", "").replace("pittsburgh25", "PGH")
            .replace("__L", " Λ").replace("__wr", " w").replace("__k", " k"))


# ------------------------------------------------------------------ figure 1
def _draw_partition(ax, inst, labels, c_h, V, title):
    from lib.campaign.partition import districts
    ds = districts(labels)
    lab = np.asarray(labels)
    if inst.meta.get("kind") == "synthetic":
        n = inst.meta["grid"]
        for b in range(inst.n):
            r, c = divmod(b, n)
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=SERIES[lab[b] % 4], alpha=0.85,
                                       edgecolor="white", linewidth=2))
        ax.set_xlim(-0.6, n + 0.6); ax.set_ylim(-0.1, n + 0.1)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        cen = {}
        for i, d in enumerate(ds):   # label at the member block nearest the centroid
            P_ = inst.pos_km[list(d)]
            cen[i] = P_[np.argmin(np.linalg.norm(P_ - P_.mean(axis=0), axis=1))]
    else:
        gdf = inst.gdf.copy()
        gdf["d"] = lab
        for i in range(len(ds)):
            gdf[gdf["d"] == i].plot(ax=ax, color=SERIES[i % 4], alpha=0.85, edgecolor="white",
                                    linewidth=1.5)
        cen = {i: np.asarray(gdf[gdf["d"] == i].geometry.union_all().representative_point().coords[0]) / 1000.0
               for i in range(len(ds))}
        ax.set_xticks([]); ax.set_yticks([])
    dx, dy = inst.depot_km if inst.meta.get("kind") == "synthetic" else inst.depot_km
    if inst.meta.get("kind") != "synthetic":
        dx, dy = dx * 1000, dy * 1000
        for i, p in cen.items():
            cen[i] = p * 1000
    ax.plot(dx, dy, marker="s", color=INK, markersize=7, markeredgecolor="white")
    # nudge labels that would overlap (same row, closer than one label width)
    unit = 1.0 if inst.meta.get("kind") == "synthetic" else 1000.0 * float(np.sqrt(inst.area_km2.mean()))
    placed = []
    for i in sorted(cen, key=lambda j: (-cen[j][1], cen[j][0])):
        p = np.array(cen[i], dtype=float)
        for q in placed:
            if abs(p[0] - q[0]) < 1.4 * unit and abs(p[1] - q[1]) < 0.35 * unit:
                p[1] -= 0.45 * unit
        cen[i] = p
        placed.append(p)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, p in cen.items():
        txt = f"{60 * c_h[i]:.0f} min · {V[i]} veh" if c_h[i] is not None else f"{V[i]} veh"
        ax.text(p[0], p[1], txt, ha="center", va="center", fontsize=7, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_aspect("equal"); ax.grid(False)


def fig1_partitions(root, cells: List[str], out):
    from lib.campaign.instance import pittsburgh, synthetic_grid
    fig, axes = plt.subplots(len(cells), 3, figsize=(10, 3.4 * len(cells)), squeeze=False)
    for r, cid in enumerate(cells):
        with open(os.path.join(root, "cells", cid, "cell.json")) as fh:
            c = json.load(fh)
        m = c["instance"]
        inst = pittsburgh() if m.get("kind") == "real" else synthetic_grid(m["grid"], m["profile"], m["depot"])
        for j, arm in enumerate(("A", "B", "D")):
            with open(os.path.join(root, "cells", cid, "M", "locked", arm, "design.json")) as fh:
                d = json.load(fh)
            name = {"A": "A: common-schedule design", "B": "B: A's districts, own headways",
                    "D": "D: joint design"}[arm]
            _draw_partition(axes[r, j], inst, d["labels"], d["c_h"], d["V"],
                            f"{_short(cid)}\n{name}  (J = {d['meta']['M_objective']:.1f})")
    fig.suptitle("Sequential versus joint districts and headways (Track M)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ helpers
def _dotplot(ax, rows, series, xlabel, title, colors=None):
    """rows: list of labels; series: [(name, [(point, lo, hi) or None per row])].

    ``colors`` maps each series to a fixed palette slot, so a track keeps its
    colour across panels (colour follows the entity, never its position).
    """
    y = np.arange(len(rows))
    off = np.linspace(-0.22, 0.22, len(series)) if len(series) > 1 else [0.0]
    colors = colors or list(range(len(series)))
    for s_, (name, vals) in enumerate(series):
        s = colors[s_]
        for i, v in enumerate(vals):
            if v is None or not np.isfinite(v[0]):
                continue
            p, lo, hi = v
            if lo is not None and np.isfinite(lo):
                ax.plot([lo, hi], [y[i] + off[s_]] * 2, color=SERIES[s], lw=2, solid_capstyle="round")
            ax.plot(p, y[i] + off[s_], "o", color=SERIES[s], markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1, label=name if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(rows, fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel(xlabel); ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(axis="y", visible=False)


def _rel(r, ref=None):
    """Contrast as % of its reference arm's value (stored by Campaign.judged)."""
    if r is None:
        return None
    ref = r.get("ref") if ref is None else ref
    if not ref or not np.isfinite(ref):
        return None
    return (100 * r["point"] / ref, 100 * r["lo"] / ref, 100 * r["hi"] / ref)


# ------------------------------------------------------------------ figure 2
def fig2_point1(res, out):
    rows = res["point1"]
    labels = [f"{_short(r['instance'])} Λ{r['Lambda']:g} w{r['wr']:g} k{r['k']}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.28 * len(rows) + 1.8), sharey=True)
    for ax, gap in zip(axes, ("A-B", "B-D")):
        model = [(100 * r["M"][f"{gap}_rel"], np.nan, np.nan) for r in rows]
        opJ = [_rel(r["operational"].get(f"{gap}+cal|J_hat")) for r in rows]
        opS = [_rel(r["operational"].get(f"{gap}+cal|S_sys")) for r in rows]
        _dotplot(ax, labels, [("model objective (Track M)", model),
                              ("simulated Ĵ, calibrated fleets", opJ),
                              ("simulated system score S_sys, calibrated fleets", opS)],
                 "gain, % of the restricted design's value (positive favours the richer design)",
                 {"A-B": "A − B: differentiated headways on fixed districts",
                  "B-D": "B − D: value of anticipating headways when drawing districts"}[gap])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out, dpi=200); plt.close(fig)


# ------------------------------------------------------------------ figure 3
def fig3_point2(res, out):
    p2 = res["point2a"]
    lab_a = [f"{_short(r['instance'])} Λ{r['Lambda']:g} w{r['wr']:g} k{r['k']}" for r in p2]
    ser_a = [("model objective (Track M)",
              [(100 * r["M"]["I_diff_rel"], np.nan, np.nan) if "M" in r else None for r in p2]),
             ("simulated Ĵ (Track E)", [_rel(r["E"]["I_diff"]) if "E" in r else None for r in p2]),
             ("simulated S_sys (Track S)", [_rel(r["S"]["I_diff"]) if "S" in r else None for r in p2])]
    p3 = [r for r in res["point2b"] if max(r["K"]) == max(max(x["K"]) for x in res["point2b"])] \
        if res["point2b"] else []
    groups = sorted({(r["instance"], r["Lambda"], r["wr"]) for r in p3})
    lab_b = [f"{_short(g[0])} Λ{g[1]:g} w{g[2]:g}" for g in groups]
    def pick(track):
        out_ = []
        for g in groups:
            r = next((x for x in p3 if (x["instance"], x["Lambda"], x["wr"]) == g and x["track"] == track), None)
            out_.append(None if r is None else _rel(r["I_rule"]))
        return out_
    ser_b = [("simulated Ĵ (Track E)", pick("E")), ("simulated S_sys (Track S)", pick("S"))]
    h = max(len(lab_a), len(lab_b))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.28 * h + 1.8),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    _dotplot(axes[0], lab_a, ser_a, "I_diff, % of R_C (positive: complementary savings)",
             "Partition optimisation × timing differentiation (workload reference)")
    if groups:
        _dotplot(axes[1], lab_b, ser_b, "I_rule, % of U_Q (positive: districting favours recurring)",
                 f"Districting × dispatch rule, best over k ≤ {max(p3[0]['K'])}", colors=[1, 2])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out, dpi=200); plt.close(fig)


# ------------------------------------------------------------------ figure 4
def fig4_constraints(res, root, out):
    fz = res.get("feasibility")
    odd = [r for r in res["point1"] if "odd=" in r["instance"] or r["instance"].startswith("grid5_uniform")
           and r["Lambda"] == 50.0 and r["k"] == 3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    xs = {"s=0": 0.0}
    rows = []
    for r in odd:
        inst = r["instance"]
        if "odd=" in inst:
            mp = inst.split("odd=")[1].split("|")[0]
            s = float(inst.split("s=")[1])
        else:
            mp, s = "none", 0.0
        rows.append((mp, s, 100 * r["M"]["B-D_rel"], 100 * r["M"]["A-B_rel"]))
    for i, mp in enumerate(("contiguous", "dispersed")):
        pts = sorted([(s, bd, ab) for m, s, bd, ab in rows if m == mp or m == "none"])
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=SERIES[i], lw=2,
                    markersize=5, label=f"B − D, {mp} ODD zone")
            ax.plot([p[0] for p in pts], [p[2] for p in pts], "--o", color=SERIES[i], lw=1.2,
                    markersize=4, label=f"A − B, {mp} ODD zone")
    ax.set_xlabel("ODD cost per dispatch s (vehicle-km equivalents)")
    ax.set_ylabel("gain on the model objective, % of A")
    ax.set_title("Constraint compensation (5×5 uniform, Λ 50, w 3, k 3)", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False)
    ax = axes[1]
    if fz:
        rows_ = fz["rows"]
        ylab = sorted({(r["profile"], r["Lambda"]) for r in rows_})
        xlab = sorted({(r["k"], r["budget"] - r["k"]) for r in rows_})
        for yi, (pf, L) in enumerate(ylab):
            for xi, (k, extra) in enumerate(xlab):
                r = next(x for x in rows_ if x["profile"] == pf and x["Lambda"] == L and x["k"] == k
                         and x["budget"] - x["k"] == extra)
                cls = r["classification"]
                ax.add_patch(plt.Rectangle((xi, yi), 1, 1, facecolor=STATUS[cls], edgecolor="white", lw=2))
                ax.text(xi + 0.5, yi + 0.5, f"{r['n_feasible_common']}/{r['n_feasible_joint']}",
                        ha="center", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, len(xlab)); ax.set_ylim(0, len(ylab))
        ax.set_xticks(np.arange(len(xlab)) + 0.5)
        ax.set_xticklabels([f"k{k}\nbudget k+{e}" for k, e in xlab], fontsize=7)
        ax.set_yticks(np.arange(len(ylab)) + 0.5)
        ax.set_yticklabels([f"{p} Λ{L:g}" for p, L in ylab], fontsize=7.5)
        ax.grid(False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in STATUS.values()]
        ax.legend(handles, [f"{k}" for k in STATUS], fontsize=7, frameon=False,
                  loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
        ax.set_title("Exact 3×3 feasibility (cell text: feasible partitions, common / joint)",
                     loc="left", fontsize=9.5)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


# ------------------------------------------------------------------ figure 5
def fig5_external(res, out, instance_prefix="pittsburgh25", horizon=6.0):
    ex = [r for r in res.get("external", []) if r["instance"].startswith(instance_prefix)
          and r["horizon_h"] == horizon and "__budget4x" not in r["cell"]]
    lams = sorted({r["Lambda"] for r in ex})
    if not lams:
        return
    fig, axes = plt.subplots(1, len(lams), figsize=(4.2 * len(lams), 4), squeeze=False)
    arms = [("X_joint", "joint recurring (ours)"), ("X_carlsson_rec", "Carlsson territories, recurring"),
            ("X_count", "Carlsson territories, count-triggered (adapted)")]
    for ax, L in zip(axes[0], lams):
        rows = sorted([r for r in ex if r["Lambda"] == L], key=lambda r: r["wr"])
        for s, (arm, name) in enumerate(arms):
            pts = [(r["test"][arm]["provider_total_rate"], 60 * r["test"][arm]["mean_total_h"], r["wr"])
                   for r in rows if arm in r["test"]]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=SERIES[s], lw=1, alpha=0.6)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=SERIES[s], markersize=6,
                    markeredgecolor="white", label=name)
            groups = {}
            for p in pts:      # one label per coincident point ("w3, w10")
                groups.setdefault((round(p[0], 3), round(p[1], 3)), []).append(f"{p[2]:g}")
            for (x_, y_), ws in groups.items():
                ax.annotate("w" + ", ".join(ws), (x_, y_), textcoords="offset points", xytext=(4, 3),
                            fontsize=6.5, color=INK2)
        ax.set_xlabel("provider cost per hour (km + fleet)")
        ax.set_ylabel("mean passenger time (min)")
        ax.set_title(f"Pittsburgh, Λ = {L:g} per hour", loc="left", fontsize=9.5)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("External architectures on held-out scenarios (each point: the design selected for that w)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def build_all(root: str, res: Dict, fig_dir: str = None, map_cells=None):
    fig_dir = fig_dir or os.path.join(root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    made = []
    if map_cells:
        fig1_partitions(root, map_cells, os.path.join(fig_dir, "fig1_partitions.png")); made.append("fig1")
    if res.get("point1"):
        fig2_point1(res, os.path.join(fig_dir, "fig2_point1_gains.png")); made.append("fig2")
    if res.get("point2a"):
        fig3_point2(res, os.path.join(fig_dir, "fig3_point2_interactions.png")); made.append("fig3")
    fig4_constraints(res, root, os.path.join(fig_dir, "fig4_constraints.png")); made.append("fig4")
    if res.get("external"):
        fig5_external(res, os.path.join(fig_dir, "fig5_external.png")); made.append("fig5")
    return made
