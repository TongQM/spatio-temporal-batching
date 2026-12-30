"""One district of the batched service, simulated once per headway and replayed per fleet.

``lib.sim_metrics.simulate_batched`` runs every district independently: a district's
riders, tours and vehicles never touch another district's.  For a fixed headway C
the tours do not depend on the fleet either (a tour is the nearest-neighbour tour
through the riders of one window); only the departure times do.  So one district
at one headway can be simulated once and its queue replayed for every fleet size
V, which is what choosing headway and fleet together needs.

This module reproduces simulate_batched exactly, rider by rider:

* windows [w C, (w + 1) C) for w < ceil(H / C), the last one cut at the horizon;
* one nearest-neighbour tour per non-empty window (lib.geometry.nn_tour, riders in
  the scenario's own order);
* departure = max(window end, earliest time one of the V vehicles is free), and
  that vehicle is busy for the tour's length at the given speed;
* wait = max(departure - arrival, 0); ride = distance along the tour to the rider.

tests/test_district_replay.py checks it against simulate_batched.  It is part of
the EVALUATION layer: no BHH, no surrogate tour, nothing from the design model.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from lib.geometry import nn_tour


@dataclass
class DistrictRun:
    """Tours of one district at one headway over a set of days."""
    C: float
    n_days: int
    horizon_h: float
    win_day: np.ndarray        # (W,) day of each non-empty window
    win_close: np.ndarray      # (W,) scheduled departure (window end), h
    win_tour_h: np.ndarray     # (W,) tour duration, h
    win_km: np.ndarray         # (W,) tour length incl. the return leg, km
    rider_win: np.ndarray      # (n,) window of each rider
    rider_arrival: np.ndarray  # (n,) arrival time, h
    rider_ride_h: np.ndarray   # (n,) in-vehicle time, h
    rider_day: np.ndarray      # (n,) day of each rider


def run_district(scen, block_mask: np.ndarray, depot_km, C: float, speed_kmh: float) -> DistrictRun:
    """Tours of the district whose blocks have ``block_mask`` True, at headway C (hours)."""
    H = float(scen.horizon_h)
    depot = np.asarray(depot_km, dtype=float)
    n_windows = int(np.ceil(H / C))          # the same expression as simulate_batched
    wd, wc, wt, wk = [], [], [], []
    rw, ra, rr, rdy = [], [], [], []
    for s in range(len(scen)):
        pts_all, blk_all, t_all = scen.scenarios[s], scen.block_of[s], scen.times[s]
        in_d = block_mask[blk_all]
        if not np.any(in_d):
            continue
        pts, ts = pts_all[in_d], t_all[in_d]
        for w in range(n_windows):
            lo, hi = w * C, (w + 1) * C
            m = (ts >= lo) & (ts < min(hi, H))
            if not np.any(m):
                continue
            batch, arrivals = pts[m], ts[m]
            order, cumulative, total_km = nn_tour(depot, batch)
            k = len(wd)
            wd.append(s)
            wc.append(hi)
            wt.append(total_km / speed_kmh)
            wk.append(total_km)
            rw.extend([k] * len(order))
            ra.extend(arrivals[order].tolist())
            rr.extend((cumulative / speed_kmh).tolist())
            rdy.extend([s] * len(order))
    f = lambda x, t=float: np.asarray(x, dtype=t)
    return DistrictRun(C=float(C), n_days=len(scen), horizon_h=H, win_day=f(wd, np.int64), win_close=f(wc),
                       win_tour_h=f(wt), win_km=f(wk), rider_win=f(rw, np.int64), rider_arrival=f(ra),
                       rider_ride_h=f(rr), rider_day=f(rdy, np.int64))


def departures(run: DistrictRun, V: int) -> np.ndarray:
    """Departure time of every window with V vehicles (simulate_batched's queue)."""
    dep = np.empty(len(run.win_close))
    day = -1
    free: List[float] = []
    for i in range(len(run.win_close)):
        if run.win_day[i] != day:
            day = int(run.win_day[i])
            free = [0.0] * int(V)
        t = heapq.heappop(free)
        d = max(float(run.win_close[i]), t)
        dep[i] = d
        heapq.heappush(free, d + float(run.win_tour_h[i]))
    return dep


def replay(run: DistrictRun, V: int) -> Dict:
    """Rider and provider totals of one district at fleet V; sums, so districts add up."""
    dep = departures(run, V)
    wait = np.maximum(dep[run.rider_win] - run.rider_arrival, 0.0)
    trip = wait + run.rider_ride_h
    day_max = np.full(run.n_days, -np.inf)
    if trip.size:
        np.maximum.at(day_max, run.rider_day, trip)
    return {"n": int(trip.size), "sum_wait_h": float(wait.sum()), "sum_ride_h": float(run.rider_ride_h.sum()),
            "km": float(run.win_km.sum()), "day_max_trip_h": day_max,
            "delayed": bool(np.any(dep > run.win_close + 1e-12))}


def vehicle_hours(run: DistrictRun, V: int) -> Dict:
    """Hours each vehicle works: from the start of the day until it is back from its last tour.

    A vehicle is paid for the scheduled day at least, so a day's vehicle-hours are
    sum over vehicles of max(H, last return).  Departures are those of
    ``departures``; when several vehicles are free, the one free earliest goes
    (ties by vehicle number), which decides who works late but not when anyone
    departs.  Returns the total over days and each day's last return.
    """
    H = run.horizon_h
    last = np.zeros((run.n_days, int(V)))
    day = -1
    free: List = []
    for i in range(len(run.win_close)):
        if run.win_day[i] != day:
            day = int(run.win_day[i])
            free = [(0.0, v) for v in range(int(V))]
        t, v = heapq.heappop(free)
        d = max(float(run.win_close[i]), t)
        back = d + float(run.win_tour_h[i])
        last[day, v] = back
        heapq.heappush(free, (back, v))
    return {"vehicle_hours": float(np.maximum(last, H).sum()), "day_end_h": last.max(axis=1)}


def dispatch_detail(run: DistrictRun, V: int) -> Dict:
    """What each dispatch carried and how each vehicle's day was spent, at fleet V.

    Same queue and vehicle choice as ``vehicle_hours``.  Returns per dispatch the
    riders aboard and the km driven, per day and vehicle the hours spent driving,
    and the passenger-hours on board (each rider's ride), so occupancy =
    passenger-hours / driving hours.
    """
    busy = np.zeros((run.n_days, int(V)))
    day = -1
    free: List = []
    for i in range(len(run.win_close)):
        if run.win_day[i] != day:
            day = int(run.win_day[i])
            free = [(0.0, v) for v in range(int(V))]
        t, v = heapq.heappop(free)
        d = max(float(run.win_close[i]), t)
        busy[day, v] += float(run.win_tour_h[i])
        heapq.heappush(free, (d + float(run.win_tour_h[i]), v))
    riders = np.bincount(run.rider_win, minlength=len(run.win_close)) if len(run.win_close) else np.zeros(0, int)
    return {"riders_per_dispatch": riders, "km_per_dispatch": run.win_km.copy(), "busy_h": busy,
            "passenger_h": float(run.rider_ride_h.sum()), "driving_h": float(run.win_tour_h.sum())}


def run_requests(scen, depot_km, speed_kmh: float) -> DistrictRun:
    """Fully on-demand as a DistrictRun: every request is its own window, closing at its arrival.

    Reproduces simulate_count_batched with one region and a batch of 1: a request
    is ready when it arrives, waits for the first free vehicle, and the vehicle
    drives depot -> destination -> depot.
    """
    depot = np.asarray(depot_km, dtype=float)
    wd, wc, wt, wk, ra, rr = [], [], [], [], [], []
    for s in range(len(scen)):
        pts, ts = scen.scenarios[s], scen.times[s]
        order = np.argsort(ts, kind="stable")
        for i in order:
            _, cumulative, total_km = nn_tour(depot, pts[i:i + 1])
            wd.append(s)
            wc.append(float(ts[i]))
            wt.append(total_km / speed_kmh)
            wk.append(total_km)
            ra.append(float(ts[i]))
            rr.append(float(cumulative[0]) / speed_kmh)
    n = len(wd)
    f = lambda x, t=float: np.asarray(x, dtype=t)
    return DistrictRun(C=0.0, n_days=len(scen), horizon_h=float(scen.horizon_h), win_day=f(wd, np.int64),
                       win_close=f(wc), win_tour_h=f(wt), win_km=f(wk), rider_win=np.arange(n, dtype=np.int64),
                       rider_arrival=f(ra), rider_ride_h=f(rr), rider_day=f(wd, np.int64))


def fleet_without_delay(run: DistrictRun, vmax: int = 64) -> int:
    """Smallest V at which no departure waits for a vehicle (more vehicles change nothing)."""
    if len(run.win_close) == 0:
        return 1
    for V in range(1, vmax + 1):
        if not np.any(departures(run, V) > run.win_close + 1e-12):
            return V
    return vmax


def combine(parts: Sequence[Dict], n_riders_total: int, n_days: int, horizon_h: float, fleet: int,
            Lambda: float, ell: float, wr: float) -> Dict:
    """Region totals from its districts' replays, in simulate_design's conventions (model units)."""
    n = max(int(n_riders_total), 1)
    wait = sum(p["sum_wait_h"] for p in parts) / n
    ride = sum(p["sum_ride_h"] for p in parts) / n
    km_rate = sum(p["km"] for p in parts) / (n_days * horizon_h)
    day_max = np.max(np.vstack([p["day_max_trip_h"] for p in parts]), axis=0)
    provider = km_rate + ell * fleet
    return {"S_model": provider + wr * (wait + ride) * Lambda, "provider_model": provider, "km_per_h": km_rate,
            "fleet": int(fleet), "wait_h": wait, "ride_h": ride, "trip_h": wait + ride,
            "day_worst_trip_h": float(day_max[np.isfinite(day_max)].mean()) if np.isfinite(day_max).any()
            else float("nan")}
