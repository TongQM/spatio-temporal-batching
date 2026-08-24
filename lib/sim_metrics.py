"""Per-user service metrics measured by simulation rather than closed form.

WHY
---
Each service mode used to compute user time with its own formula, and the
formulas disagreed about what they measured.  Fully on-demand charged a user the
full depot-to-destination distance, while the batched design charged
(half the tour + one-way linehaul).  In the same region with the same demand
that recorded on-demand users riding 1.73 km and batched users 1.16 km, a
consistent 1.5x gap that is definitional rather than physical: a batched user
cannot ride a *shorter* distance than a door-to-door user to the same
destination, because batching adds a detour by construction.

That discrepancy was large enough to decide a headline comparison, so the fix is
not to reconcile the formulas but to stop using them.  Every mode here is
measured the same way: sample the demand, run the service, and record what each
individual user actually experiences.

WHAT IS MEASURED
----------------
For each sampled user:
  wait_h       from arrival until the vehicle that serves them departs
  invehicle_h  actual distance travelled from the depot to THEIR drop-off point
               along the realised tour, divided by speed
  walk_h       distance to their boarding point, for modes that have one

For the provider:
  vehicle_km   every kilometre actually driven, including linehaul and the
               return leg, divided by the simulated horizon

No mode gets an approximation the others do not.  A user's ride is read off the
tour they were actually on, at the position they were actually served.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.crn import DemandScenarios, summarize, Estimate


@dataclass
class UserOutcome:
    """Per-user observations pooled across scenarios."""
    wait_h: List[float] = field(default_factory=list)
    invehicle_h: List[float] = field(default_factory=list)
    walk_h: List[float] = field(default_factory=list)

    def add(self, wait: float, invehicle: float, walk: float = 0.0) -> None:
        self.wait_h.append(float(wait))
        self.invehicle_h.append(float(invehicle))
        self.walk_h.append(float(walk))

    def __len__(self) -> int:
        return len(self.wait_h)

    def summary(self) -> Dict[str, Estimate]:
        tot = [w + v + k for w, v, k in zip(self.wait_h, self.invehicle_h, self.walk_h)]
        return {
            "wait_h": summarize(self.wait_h),
            "invehicle_h": summarize(self.invehicle_h),
            "walk_h": summarize(self.walk_h),
            "total_h": summarize(tot),
        }


@dataclass
class ProviderOutcome:
    """Per-scenario vehicle-kilometres, so a standard error is available."""
    km_per_scenario: List[float] = field(default_factory=list)
    horizon_h: float = 1.0

    def add(self, km: float) -> None:
        self.km_per_scenario.append(float(km))

    def rate_kmph(self) -> Estimate:
        return summarize([k / self.horizon_h for k in self.km_per_scenario])


def _nn_tour(depot: np.ndarray, points: np.ndarray):
    """depot -> points -> depot by nearest neighbour.

    Returns (order, cumulative_km, total_km) where cumulative_km[k] is the
    distance travelled from the depot to the k-th visited point, i.e. exactly
    the distance that user rides.
    """
    n = len(points)
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=float), 0.0
    used = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=int)
    cumulative = np.empty(n, dtype=float)
    current = np.asarray(depot, dtype=float)
    total = 0.0
    for k in range(n):
        d = np.linalg.norm(points - current, axis=1)
        d[used] = np.inf
        j = int(np.argmin(d))
        total += float(d[j])
        order[k] = j
        cumulative[k] = total
        current = points[j]
        used[j] = True
    total += float(np.linalg.norm(current - depot))
    return order, cumulative, total


def simulate_batched(
    scenarios: DemandScenarios,
    depot_km: np.ndarray,
    district_of_block: np.ndarray,
    interval_by_district: Sequence[float],
    speed_kmh: float,
    n_districts: int,
) -> Tuple[UserOutcome, ProviderOutcome]:
    """Batched service: hold demand for C_i, then run one tour per dispatch.

    A user arriving at time t in the window [k*C, (k+1)*C) is collected by the
    dispatch at (k+1)*C, so their wait is that departure minus their arrival.
    Their in-vehicle time is the distance from the depot to their own position
    in the realised tour, which is where the previous closed form was wrong.
    """
    users = UserOutcome()
    prov = ProviderOutcome(horizon_h=scenarios.horizon_h)
    depot = np.asarray(depot_km, dtype=float)

    for s in range(len(scenarios)):
        km_this_scenario = 0.0
        pts_all, blk_all = scenarios.scenarios[s], scenarios.block_of[s]
        t_all = scenarios.times[s]

        for d in range(n_districts):
            C = float(interval_by_district[d])
            if C <= 0:
                continue
            in_d = district_of_block[blk_all] == d
            if not np.any(in_d):
                continue
            pts, ts = pts_all[in_d], t_all[in_d]

            # COMPLETE windows only.  Using ceil() ran a full dispatch for the
            # final partial window, so provider cost jumped discontinuously
            # whenever horizon/C crossed an integer (106.7 -> 99.1 km/h between
            # C=0.384 and C=0.400 at a 4h horizon).  That made the frontier
            # jagged and any interpolation across it meaningless.  Demand
            # arriving after the last complete window is left unserved and
            # excluded from both sides of the metric.
            n_windows = int(np.floor(scenarios.horizon_h / C))
            if n_windows < 1:
                continue
            for w in range(n_windows):
                lo, hi = w * C, (w + 1) * C
                m = (ts >= lo) & (ts < hi)
                if not np.any(m):
                    continue
                batch, arrivals = pts[m], ts[m]
                order, cumulative, total_km = _nn_tour(depot, batch)
                km_this_scenario += total_km
                depart = hi                       # dispatch closes the window
                for k, idx in enumerate(order):
                    users.add(
                        wait=max(depart - arrivals[idx], 0.0),
                        invehicle=cumulative[k] / speed_kmh,
                    )
        prov.add(km_this_scenario)
    # Rate is over the span actually simulated.  With complete windows only, a
    # district covers floor(horizon/C)*C hours, which is <= horizon.  Using the
    # nominal horizon would understate the rate by the unsimulated remainder.
    spans = [int(np.floor(scenarios.horizon_h / float(C))) * float(C)
             for C in interval_by_district if float(C) > 0]
    if spans:
        prov.horizon_h = float(np.mean(spans))
    return users, prov


def simulate_on_demand(
    scenarios: DemandScenarios,
    depot_km: np.ndarray,
    speed_kmh: float,
    fleet_size: Optional[int] = None,
    dispatch_delay_h: float = 0.0,
) -> Tuple[UserOutcome, ProviderOutcome]:
    """Door-to-door: one vehicle per user, depot -> user -> depot.

    With a finite fleet a user waits for the first free vehicle, so the queueing
    delay is simulated rather than assumed away.  The in-vehicle time is the
    direct depot-to-destination distance, which for a single-user tour is what
    simulate_batched would also produce; the two are the same measurement, not
    two conventions.
    """
    users = UserOutcome()
    prov = ProviderOutcome(horizon_h=scenarios.horizon_h)
    depot = np.asarray(depot_km, dtype=float)

    for s in range(len(scenarios)):
        pts, ts = scenarios.scenarios[s], scenarios.times[s]
        if len(pts) == 0:
            prov.add(0.0)
            continue
        order = np.argsort(ts)
        free = [0.0] * int(fleet_size) if fleet_size else None
        km = 0.0
        for i in order:
            one_way = float(np.linalg.norm(pts[i] - depot))
            trip_h = 2.0 * one_way / speed_kmh
            if free is None:
                q = 0.0
            else:
                j = int(np.argmin(free))
                q = max(free[j] - ts[i], 0.0)
                free[j] = max(free[j], ts[i]) + trip_h
            users.add(wait=q + dispatch_delay_h, invehicle=one_way / speed_kmh)
            km += 2.0 * one_way
        prov.add(km)
    return users, prov


def simulate_fixed_route(
    scenarios: DemandScenarios,
    stop_positions_km: np.ndarray,
    cycle_time_h: float,
    route_length_km: float,
    speed_kmh: float,
    walk_speed_kmh: float = 5.04,
    destination_index: int = 0,
) -> Tuple[UserOutcome, ProviderOutcome]:
    """Fixed route: walk to the nearest stop, wait for the vehicle, ride to the hub.

    The vehicle circulates continuously, so a user arriving at time t waits until
    the vehicle next reaches their stop, and then rides the remaining arc.  Both
    are read off the stop's position in the cycle rather than approximated.
    """
    users = UserOutcome()
    prov = ProviderOutcome(horizon_h=scenarios.horizon_h)
    stops = np.asarray(stop_positions_km, dtype=float)
    n_stops = len(stops)
    if n_stops == 0:
        raise ValueError("fixed-route simulation needs at least one stop")

    # arc position of each stop within one cycle, as a fraction of cycle time
    seg = np.linalg.norm(np.diff(np.vstack([stops, stops[:1]]), axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    frac = arc / max(arc[-1] + seg[-1], 1e-12)
    stop_time = frac * cycle_time_h

    for s in range(len(scenarios)):
        pts, ts = scenarios.scenarios[s], scenarios.times[s]
        for i in range(len(pts)):
            d = np.linalg.norm(stops - pts[i], axis=1)
            j = int(np.argmin(d))
            walk_h = float(d[j]) / walk_speed_kmh
            ready = ts[i] + walk_h
            # next time the vehicle reaches stop j
            k = np.ceil((ready - stop_time[j]) / cycle_time_h)
            arrival = stop_time[j] + max(k, 0) * cycle_time_h
            wait_h = float(arrival - ready)
            # ride the remaining arc to the destination stop
            ride_frac = (frac[destination_index] - frac[j]) % 1.0
            users.add(wait=wait_h,
                      invehicle=ride_frac * cycle_time_h,
                      walk=walk_h)
        # the vehicle drives its circuit for the whole horizon
        prov.add(route_length_km * (scenarios.horizon_h / max(cycle_time_h, 1e-12)))
    return users, prov
