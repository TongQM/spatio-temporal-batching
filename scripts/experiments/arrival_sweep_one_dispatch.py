#!/usr/bin/env python3
"""Picture of one dispatch of each service at one arrival rate (illustration only).

Draws the riders of one test day around a chosen time, served by the designs the
arrival-rate sweep chose, with the simulators' own rules:

  ours          the tour-fleet re-chosen design; in each district, the riders of
                the window [w C, (w+1) C) that contains t_star, one nearest-
                neighbour tour depot -> drop-offs -> depot (simulate_batched);
  on-demand     every request in [t_star, t_star + od_min): its own vehicle,
                depot -> destination -> depot;
  fixed routes  each line's first departure at or after t_star: its loop, the
                riders who board it (first-come, at most Q), the stop where each
                gets off, and the walk to the destination (simulate_fixed_route).

Writes <folder>/one_dispatch_L<Lambda>.png.

Usage: python scripts/experiments/arrival_sweep_one_dispatch.py results/arrival_sweep/full 100
"""
from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

import arrival_sweep as sw  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, EDGE = "#1d1d1f", "#6e6e73", "#c7c7cc"


def _tour(depot, pts):
    from lib.sim_metrics import _nn_tour
    order, _, km = _nn_tour(depot, pts)
    return np.vstack([depot, pts[list(order)], depot]), float(km)


def main(folder, Lambda=100.0, t_star_h=3.0, od_min=10.0, day=0):
    import matplotlib.pyplot as plt
    from lib.baselines.simple_fixed_route import design_fixed_route
    from lib.campaign.partition import districts
    from lib.crn import sample_demand_scenarios

    os.chdir(ROOT)
    L = float(Lambda)
    g, inst, prob_dict, depot_id = sw.load_pittsburgh()
    tf = json.load(open(os.path.join(folder, "tours_fleet", f"L{L:g}.json")))
    rec = json.load(open(os.path.join(folder, f"L{L:g}.json")))
    ours = tf["arms"]["ours_rechosen_tours"]["chosen"]
    seed = int(rec["test_batches"]["seeds"][0])
    sc = sample_demand_scenarios(g, prob_dict, Lambda=L, horizon_h=sw.HORIZON_H, n_scenarios=day + 1, seed=seed)
    pts, blk, ts = sc.scenarios[day], sc.block_of[day], sc.times[day]
    depot = np.asarray(inst.depot_km, float)
    geoms = [geom for geom in g.gdf.loc[[i for i in g.gdf.index]].geometry]
    ids = list(inst.block_ids)
    geom_of = {b: g.gdf.geometry.iloc[k] for k, b in enumerate(g.short_geoid_list)}

    def fill(ax, colour_of_block, alpha=0.16):
        for i, b in enumerate(ids):
            geom = geom_of[b]
            polys = geom.geoms if hasattr(geom, "geoms") else [geom]
            for p in polys:
                x, y = p.exterior.xy
                x, y = np.asarray(x) / 1000.0, np.asarray(y) / 1000.0
                ax.fill(x, y, color=colour_of_block[i], alpha=alpha, lw=0)
                ax.plot(x, y, color="white", lw=0.8)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.6), dpi=200)
    T0 = t_star_h

    # ---- ours
    ax = axes[0]
    dist = districts(ours["labels"])
    d_of = np.empty(len(ids), int)
    for j, m in enumerate(dist):
        d_of[list(m)] = j
    fill(ax, [PALETTE[d_of[i]] for i in range(len(ids))])
    lines_txt = []
    for j, m in enumerate(dist):
        C = float(ours["c_h"][j])
        w = math.floor(T0 / C)
        lo, hi = w * C, (w + 1) * C
        sel = np.isin(blk, list(m)) & (ts >= lo) & (ts < hi)
        P = pts[sel]
        col = PALETTE[j]
        if len(P):
            path, km = _tour(depot, P)
            ax.plot(path[:-1, 0], path[:-1, 1], color=col, lw=1.8, zorder=3)
            ax.plot(path[-2:, 0], path[-2:, 1], color=col, lw=1.2, ls=(0, (3, 2)), zorder=3)
            ax.scatter(P[:, 0], P[:, 1], s=22, color=col, edgecolor="white", lw=0.8, zorder=4)
        else:
            km = 0.0
        lines_txt.append(f"District {j + 1}: every {60 * C:.0f} min, {ours['V_tours'][j]} vehicles; "
                         f"this tour {len(P)} riders, {km:.1f} km")
    ax.set_title("Ours: one tour per district per headway", fontsize=11.5, color=INK)
    ax.text(0.02, 0.02, "\n".join(lines_txt), transform=ax.transAxes, fontsize=8.3, color=INK, va="bottom")

    # ---- on-demand
    ax = axes[1]
    fill(ax, ["#8e8e93"] * len(ids), alpha=0.10)
    sel = (ts >= T0) & (ts < T0 + od_min / 60.0)
    P = pts[sel]
    km = 0.0
    for p in P:
        ax.annotate("", xy=p, xytext=depot, arrowprops=dict(arrowstyle="-|>", color=PALETTE[1], lw=1.2,
                                                           shrinkA=0, shrinkB=2, mutation_scale=8), zorder=3)
        km += 2 * float(np.linalg.norm(p - depot))
    ax.scatter(P[:, 0], P[:, 1], s=22, color=PALETTE[1], edgecolor="white", lw=0.8, zorder=4)
    V_od = int(rec["services"]["od"]["chosen"]["V"])
    ax.set_title(f"Fully on-demand: one vehicle per request", fontsize=11.5, color=INK)
    ax.text(0.02, 0.02, f"Requests in a {od_min:.0f}-min window: {len(P)}\n"
                        f"{len(P)} separate vehicle trips, out and back: {km:.1f} km\n"
                        f"Fleet {V_od} vehicles, no pooling", transform=ax.transAxes, fontsize=8.3,
            color=INK, va="bottom")

    # ---- fixed routes
    ax = axes[2]
    Lb = int(rec["services"]["fr"]["chosen"]["L"])
    fr = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, Lb, L, sw.WR_MODEL,
                            sw.L_MODEL, Q=sw.Q, eps=sw.EPS, speed=sw.SPEED)
    fill(ax, [PALETTE[fr.block_line[i]] for i in range(len(ids))])
    lines_txt = []
    for li, ln in enumerate(fr.lines):
        col = PALETTE[li]
        loop = np.vstack([depot, ln.stops_km, depot])
        ax.plot(loop[:-1, 0], loop[:-1, 1], color=col, lw=1.8, zorder=3)
        ax.plot(loop[-2:, 0], loop[-2:, 1], color=col, lw=1.2, ls=(0, (3, 2)), zorder=3)
        ax.scatter(ln.stops_km[:, 0], ln.stops_km[:, 1], s=26, marker="s", color="white", edgecolor=col,
                   lw=1.2, zorder=4)
        T = ln.T_h
        # the departure at or after t_star, and the riders it carries (same FIFO rule as the simulator)
        m = fr.block_line[blk] == li
        tt, pp = ts[m], pts[m]
        slot = np.floor(tt / T + 1e-12).astype(int) + 1
        dep_slot = np.empty(len(tt), int)
        cur, used = 0, 0
        for i in range(len(tt)):
            if slot[i] > cur:
                cur, used = slot[i], 0
            elif used >= sw.Q:
                cur, used = cur + 1, 0
            dep_slot[i] = cur
            used += 1
        target = int(math.ceil(T0 / T - 1e-12))
        on = dep_slot == target
        R = pp[on]
        if len(R):
            d = np.linalg.norm(R[:, None, :] - ln.stops_km[None, :, :], axis=2)
            st = ln.stops_km[np.argmin(d, axis=1)]
            for a, b in zip(st, R):
                ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=0.9, ls=(0, (1, 1.5)), zorder=3)
            ax.scatter(R[:, 0], R[:, 1], s=22, color=col, edgecolor="white", lw=0.8, zorder=5)
        lines_txt.append(f"Line {li + 1}: every {60 * T:.0f} min, {ln.V} vehicle; this trip {len(R)} riders, "
                         f"{ln.loop_km:.1f} km loop")
    ax.set_title("Fixed routes: each line's next trip", fontsize=11.5, color=INK)
    ax.text(0.02, 0.02, "\n".join(lines_txt), transform=ax.transAxes, fontsize=8.3, color=INK, va="bottom")

    for ax in axes:
        ax.scatter([depot[0]], [depot[1]], marker="*", s=230, color=INK, edgecolor="white", lw=1.0, zorder=6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        xs = inst.pos_km[:, 0]
        ys = inst.pos_km[:, 1]
        pad = 1.2
        ax.set_xlim(xs.min() - pad, xs.max() + pad)
        ax.set_ylim(ys.min() - pad - 3.0, ys.max() + pad)
    hh, mm = divmod(int(round(T0 * 60)), 60)
    fig.suptitle(f"One dispatch of each service, Pittsburgh, {L:g} riders per hour "
                 f"(test day {day + 1}, {hh} h {mm:02d} min into the service day)",
                 fontsize=12.5, color=INK)
    fig.text(0.5, 0.015, "Star: depot, where every rider starts. Dots: riders' destinations. Solid: driven with "
                         "riders on board; dashed: empty return to the depot (on-demand returns are not drawn). "
                         "Squares: fixed-route stops; dotted: walk from the stop.", ha="center", fontsize=8.8,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = os.path.join(folder, f"one_dispatch_L{L:g}.png")
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/arrival_sweep/full",
         float(sys.argv[2]) if len(sys.argv) > 2 else 100.0)
