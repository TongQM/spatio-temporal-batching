"""A transparent multi-line fixed-route service for the arrival-rate sweep.

ADAPTED, not a published model.  It stands in for the MiND-VRP adaptation in
fr_detour.py, whose Benders objective rewards each rider assigned to a trip
(w_r x 10,000 per rider) per TRIP rather than per hour: a longer headway puts
more riders on a trip, so the reward grows with the headway and the design
takes the longest headway on its grid whatever the demand (3 h on every
Pittsburgh cell of the four-city sweep).

Service (last mile, all riders start at the depot):

* L lines.  A line is an angular sector of blocks around the depot, the
  sectors balanced by demand mass.  Its stops are the centroids of its blocks.
* Every trip drives the closed loop depot -> stops (nearest-neighbour order)
  -> depot, whether or not anyone rides.  Trips leave every T_l.
* A rider joins the line of their block and boards the first departure
  strictly after arrival; at most Q board per departure, oldest first, and
  the rest wait for the next one.
* The rider alights at the stop of their line nearest their destination and
  walks the rest at walk_kmh.
* Fleet of a line: ceil(loop hours / T_l).  Every vehicle is back for its next
  trip by construction, so no departure is late.

Design (the line model, per line l with demand rate lam_l):

    cost_l(T) = loop_km / T + l_fleet * ceil(loop_h / T)
                + w_r * lam_l * (T / 2 + ride_l + walk_l)

minimised over the 1-180 minute menu subject to the seat filter
lam_l * T <= lambda_bar(Q, eps), the same filter our design uses.  This is the
standard frequency trade-off of transit line design (operator cost against all
riders' time); the number of lines is chosen on validation days.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from lib.campaign.model import lambda_bar

MENU_H = np.arange(1, 181, dtype=float) / 60.0


@dataclass
class Line:
    blocks: List[int]            # block indices served
    stops_km: np.ndarray         # (m, 2) stop positions in loop order
    stop_blocks: List[int]       # block index of each stop, loop order
    cum_km: np.ndarray           # (m,) distance from the depot to each stop along the loop
    loop_km: float
    mass: float
    T_h: float = float("nan")
    V: int = 0
    model_cost: float = float("nan")


@dataclass
class FRDesign:
    lines: List[Line]
    depot_km: np.ndarray
    block_line: np.ndarray       # (N,) line index of each block
    meta: Dict = field(default_factory=dict)

    @property
    def fleet(self) -> int:
        return int(sum(l.V for l in self.lines))


def _nn_loop(depot, pts):
    """Nearest-neighbour order from the depot; returns order, cumulative km, loop km."""
    n = len(pts)
    used = np.zeros(n, bool)
    cur = np.asarray(depot, float)
    order, cum, tot = [], [], 0.0
    for _ in range(n):
        d = np.linalg.norm(pts - cur, axis=1)
        d[used] = np.inf
        j = int(np.argmin(d))
        tot += float(d[j])
        used[j] = True
        order.append(j)
        cum.append(tot)
        cur = pts[j]
    tot += float(np.linalg.norm(cur - depot))
    return order, np.asarray(cum), tot


def _loop_km(depot, pts, order):
    path = np.vstack([depot, pts[list(order)], depot])
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _two_opt_loop(depot, pts, w):
    """Nearest-neighbour loop improved by 2-opt, then run in the direction with the shorter mean ride.

    ``w`` is each stop's share of the line's riders.  Riders are on board from the
    depot to their stop, so the direction matters for them though not for the loop.
    Returns order, cumulative km, loop km like _nn_loop.
    """
    order, _, _ = _nn_loop(depot, pts)
    order = list(order)
    best = _loop_km(depot, pts, order)
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 1, len(order)):
                cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                km = _loop_km(depot, pts, cand)
                if km < best - 1e-12:
                    order, best, improved = cand, km, True

    def cum_of(o):
        path = np.vstack([depot, pts[o]])
        return np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    fwd, rev = cum_of(order), cum_of(order[::-1])
    if float((w[order] * fwd).sum()) <= float((w[order[::-1]] * rev).sum()):
        return order, fwd, best
    return order[::-1], rev, best


def sector_lines(pos_km, prob, depot_km, L: int) -> List[List[int]]:
    """L contiguous angular sectors around the depot with roughly equal demand mass."""
    rel = pos_km - depot_km
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    order = np.argsort(ang, kind="stable")
    # start the sweep at the largest angular gap, so no sector straddles it
    a = ang[order]
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
    start = (int(np.argmax(gaps)) + 1) % len(order)
    order = np.roll(order, -start)
    target = prob.sum() / L
    groups, cur, acc = [], [], 0.0
    for j in order:
        cur.append(int(j))
        acc += float(prob[j])
        if acc >= target * (len(groups) + 1) - 1e-12 and len(groups) < L - 1:
            groups.append(cur)
            cur = []
    groups.append(cur)
    return [g for g in groups if g]


def _line_geometry(pos_km, prob, area_km2, depot_km, g, speed, walk_kmh, loop):
    pts = pos_km[g]
    mass = float(prob[g].sum())
    if loop == "2opt":
        order, cum, loop_km = _two_opt_loop(np.asarray(depot_km, float), pts, prob[g] / max(mass, 1e-15))
    elif loop == "nn":
        order, cum, loop_km = _nn_loop(depot_km, pts)
    else:
        raise ValueError(f"loop must be 'nn' or '2opt', got {loop!r}")
    stop_blocks = [g[o] for o in order]
    w = prob[stop_blocks] / max(mass, 1e-15)
    ride = float((w * cum).sum()) / speed
    walk = float((w * (2.0 / 3.0) * np.sqrt(area_km2[stop_blocks] / np.pi)).sum()) / walk_kmh
    return pts, order, cum, loop_km, stop_blocks, mass, ride, walk


def design_fixed_route(pos_km, prob, area_km2, depot_km, L: int, Lambda: float,
                       wr: float, l_fleet: float, Q: int = 12, eps: float = 0.05,
                       speed: float = 30.0, walk_kmh: float = 5.0, loop: str = "nn") -> FRDesign:
    """``loop='nn'`` keeps the nearest-neighbour loop the arrival sweep ran; '2opt' improves it."""
    lam_cap = float(lambda_bar(np.array([float(Q)]), eps)[0])
    loop_rule = loop
    groups = sector_lines(pos_km, prob, depot_km, L)
    block_line = np.full(len(prob), -1, int)
    lines = []
    for li, g in enumerate(groups):
        pts, order, cum, loop, stop_blocks, mass, ride, walk = _line_geometry(
            pos_km, prob, area_km2, depot_km, g, speed, walk_kmh, loop_rule)
        lam = Lambda * mass
        loop_h = loop / speed
        best = None
        for T in MENU_H:
            if lam * T > lam_cap * (1 + 1e-12):
                continue
            V = int(math.ceil(loop_h / T - 1e-12))
            c = loop / T + l_fleet * V + wr * lam * (T / 2.0 + ride + walk)
            if best is None or c < best[0] - 1e-12:
                best = (c, T, V)
        if best is None:          # even the shortest headway overflows the seats
            T = MENU_H[0]
            best = (float("inf"), T, int(math.ceil(loop_h / T - 1e-12)))
        ln = Line(blocks=list(g), stops_km=pts[order], stop_blocks=stop_blocks, cum_km=cum,
                  loop_km=loop, mass=mass, T_h=float(best[1]), V=int(best[2]),
                  model_cost=float(best[0]))
        lines.append(ln)
        block_line[g] = li
    return FRDesign(lines=lines, depot_km=np.asarray(depot_km, float), block_line=block_line,
                    meta={"L": L, "Lambda": Lambda, "seat_cap_expected": lam_cap, "loop": loop_rule})


def budget_fixed_route(pos_km, prob, area_km2, depot_km, L: int, V_total: int, Lambda: float,
                       speed: float = 30.0, walk_kmh: float = 5.0, loop: str = "2opt") -> FRDesign:
    """L lines sharing exactly V_total vehicles, run for riders' time (the same-fleet comparison).

    Each line's vehicles run back to back, so its headway is loop time / v_l: the
    shortest headway those vehicles allow.  Vehicles go one at a time to the line
    whose riders' expected wait falls most, lam_l * loop_h / 2 * (1/v - 1/(v+1)),
    which is the exact greedy for this separable convex allocation.  Seats are not
    in the rule; the simulator holds riders beyond Q for the next trip.
    """
    if V_total < L:
        raise ValueError(f"{V_total} vehicles cannot run {L} lines")
    groups = sector_lines(pos_km, prob, depot_km, L)
    geo = [_line_geometry(pos_km, prob, area_km2, depot_km, g, speed, walk_kmh, loop) for g in groups]
    lam = np.array([Lambda * x[5] for x in geo])
    loop_h = np.array([x[3] / speed for x in geo])
    v = np.ones(len(groups), int)
    for _ in range(int(V_total) - len(groups)):
        gain = lam * loop_h / 2.0 * (1.0 / v - 1.0 / (v + 1))
        v[int(np.argmax(gain))] += 1
    block_line = np.full(len(prob), -1, int)
    lines = []
    for li, (g, (pts, order, cum, lkm, stop_blocks, mass, ride, walk)) in enumerate(zip(groups, geo)):
        # A sector holding only the depot's own block has a zero-length loop, so
        # loop / v would be a zero headway; run it at the shortest menu headway.
        # Seen with 8+ lines on Kiski with even-per-km2 demand; other lines unchanged.
        T = float(loop_h[li] / v[li]) if lkm > 0 else float(MENU_H[0])
        lines.append(Line(blocks=list(g), stops_km=pts[order], stop_blocks=stop_blocks, cum_km=cum,
                          loop_km=lkm, mass=mass, T_h=T, V=int(v[li])))
        block_line[g] = li
    return FRDesign(lines=lines, depot_km=np.asarray(depot_km, float), block_line=block_line,
                    meta={"L": L, "Lambda": Lambda, "V_total": int(V_total), "loop": loop})


def _line_vehicle_hours(last_slot: int, T: float, V: int, loop_h: float, H: float) -> float:
    """Trips leave at T, 2T, ..., last_slot*T, vehicle (s - 1) mod V taking trip s.

    Each vehicle works from 0 until it is back from its last trip, and at least
    the scheduled day H.
    """
    out = 0.0
    for v in range(V):
        if last_slot >= v + 1:
            s_v = last_slot - ((last_slot - 1 - v) % V)
            out += max(H, s_v * T + loop_h)
        else:
            out += H
    return out


def simulate_fixed_route(design: FRDesign, scen, Q: int = 12, speed: float = 30.0,
                         walk_kmh: float = 5.0) -> Dict:
    """Simulate on lib.crn DemandScenarios; returns rates per hour of the horizon."""
    H = float(scen.horizon_h)
    S = len(scen.scenarios)
    km = 0.0
    tot_wait = tot_ride = tot_walk = 0.0
    n = 0
    trips = 0
    vh = 0.0                      # vehicle-hours: each vehicle from 0 until back from its last trip, at least H
    line_riders = np.zeros(len(design.lines), int)
    line_trips = np.zeros(len(design.lines), int)
    day_end = np.zeros(S)
    rec = {"scenario": [], "wait_h": [], "invehicle_h": [], "walk_h": [], "line": []}
    for s in range(S):
        pts, blk, t = scen.scenarios[s], scen.block_of[s], scen.times[s]
        for li, ln in enumerate(design.lines):
            T = ln.T_h
            base_trips = int(math.floor(H / T + 1e-12))
            m = design.block_line[blk] == li
            if not m.any():
                trips += base_trips
                line_trips[li] += base_trips
                km += base_trips * ln.loop_km
                vh += _line_vehicle_hours(base_trips, T, ln.V, ln.loop_km / speed, H)
                day_end[s] = max(day_end[s], base_trips * T + ln.loop_km / speed if base_trips else 0.0)
                continue
            tt, pp = t[m], pts[m]
            # alighting stop: the line's stop nearest the destination
            d = np.linalg.norm(pp[:, None, :] - ln.stops_km[None, :, :], axis=2)
            st = np.argmin(d, axis=1)
            walk = d[np.arange(len(st)), st] / walk_kmh
            ride = ln.cum_km[st] / speed
            # FIFO, at most Q per departure; first slot strictly after arrival
            slot = np.floor(tt / T + 1e-12).astype(int) + 1
            dep = np.empty(len(tt))
            cur_slot, used = 0, 0
            for i in range(len(tt)):           # tt is sorted
                if slot[i] > cur_slot:
                    cur_slot, used = slot[i], 0
                elif used >= Q:
                    cur_slot, used = cur_slot + 1, 0
                dep[i] = cur_slot * T
                used += 1
            last_slot = max(base_trips, cur_slot)
            trips += last_slot
            line_trips[li] += last_slot
            line_riders[li] += len(tt)
            km += last_slot * ln.loop_km
            vh += _line_vehicle_hours(last_slot, T, ln.V, ln.loop_km / speed, H)
            day_end[s] = max(day_end[s], last_slot * T + ln.loop_km / speed if last_slot else 0.0)
            tot_wait += float((dep - tt).sum())
            tot_ride += float(ride.sum())
            tot_walk += float(walk.sum())
            n += len(tt)
            rec["scenario"].append(np.full(len(tt), s, dtype=np.int64))
            rec["wait_h"].append(dep - tt)
            rec["invehicle_h"].append(ride)
            rec["walk_h"].append(walk)
            rec["line"].append(np.full(len(tt), li, dtype=np.int64))
    span = S * H
    fleet = design.fleet
    return {"km_per_h": km / span, "fleet": fleet, "n_riders": n,
            "vehicle_hours_per_h": vh / span, "day_end_h": day_end,
            # per line, summed over days: riders carried and trips run (empty trips included)
            "line_riders": line_riders, "line_trips": line_trips,
            "rider_hours_per_h": (tot_wait + tot_ride + tot_walk) / span,
            "wait_h": tot_wait / max(n, 1), "ride_h": tot_ride / max(n, 1),
            "walk_h": tot_walk / max(n, 1), "trips_per_h": trips / span,
            "headways_min": [60.0 * ln.T_h for ln in design.lines],
            "loops_km": [ln.loop_km for ln in design.lines],
            "fleet_by_line": [ln.V for ln in design.lines],
            # every rider, for statistics a mean cannot give (the worst rider of a day)
            "rider_records": {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in rec.items()}}
