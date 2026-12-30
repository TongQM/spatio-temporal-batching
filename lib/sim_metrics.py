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
from lib.geometry import nn_tour


@dataclass
class UserOutcome:
    """Per-user observations pooled across scenarios."""
    wait_h: List[float] = field(default_factory=list)
    invehicle_h: List[float] = field(default_factory=list)
    walk_h: List[float] = field(default_factory=list)
    # The part of the wait spent on a vehicle that has not come back yet, as
    # opposed to waiting for the dispatch itself.  A timetable promises a
    # rider at most one interval, and it can only keep that promise if the
    # vehicle returns; a count-triggered rule promises nothing and has no
    # mechanism that makes the vehicle return either.  Splitting the wait says
    # which of the two is costing the rider.
    vehicle_delay_h: List[float] = field(default_factory=list)
    # The demand scenario (test day) each user arrived in, -1 when the caller
    # did not say.  Worst-user statistics are per day, so the pooled lists
    # alone cannot give them.
    scenario: List[int] = field(default_factory=list)
    # Populated only when a simulator is asked for per_district output.
    by_district: Optional[Dict[int, "UserOutcome"]] = None

    def add(self, wait: float, invehicle: float, walk: float = 0.0,
            vehicle_delay: float = 0.0, scenario: int = -1) -> None:
        self.scenario.append(int(scenario))
        self.wait_h.append(float(wait))
        self.invehicle_h.append(float(invehicle))
        self.walk_h.append(float(walk))
        self.vehicle_delay_h.append(float(vehicle_delay))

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
    # Populated only when a simulator is asked for per_district output.
    km_by_district: Optional[Dict[int, float]] = None
    # Count-triggered dispatch only: how many tours each district ran and how
    # many vehicle-hours they took.  A count rule publishes no timetable, so its
    # stability cannot be read off a headway; it is busy time over elapsed time,
    # which is Carlsson's workload factor.
    dispatches_by_district: Optional[Dict[int, int]] = None
    busy_h_by_district: Optional[Dict[int, float]] = None

    def add(self, km: float) -> None:
        self.km_per_scenario.append(float(km))

    def rate_kmph(self) -> Estimate:
        return summarize([k / self.horizon_h for k in self.km_per_scenario])


# Shared with lib/baselines/base.py via lib/geometry.py; see the note there on
# why three identical copies of this tour were a hazard rather than a redundancy.
_nn_tour = nn_tour


def district_tour_hours(
    scenarios: DemandScenarios,
    depot_km: np.ndarray,
    district_of_block: np.ndarray,
    interval_by_district: Sequence[float],
    speed_kmh: float,
    n_districts: int,
) -> List[np.ndarray]:
    """Realised round-trip time of every dispatch, per district.

    Windowing here matches simulate_batched exactly: a district's batch is the
    arrivals in [w*C, (w+1)*C), whatever time the vehicle actually leaves.  The
    batch therefore does not depend on the fleet, which is what makes it sound
    to size the fleet from these tours and then simulate with that fleet -- the
    tours do not move underneath the decision.

    Returned times include both depot legs, because the constraint being sized
    against is the vehicle being back at the depot, not the last user alighting.
    """
    horizon = float(scenarios.horizon_h)
    depot = np.asarray(depot_km, dtype=float)
    out: List[List[float]] = [[] for _ in range(n_districts)]

    for s in range(len(scenarios)):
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
            for window in range(int(np.ceil(horizon / C))):
                lo, hi = window * C, (window + 1) * C
                m = (ts >= lo) & (ts < min(hi, horizon))
                if not np.any(m):
                    continue
                _order, _cum, total_km = _nn_tour(depot, pts[m])
                out[d].append(total_km / speed_kmh)
    return [np.asarray(x, dtype=float) for x in out]


def simulate_batched(
    scenarios: DemandScenarios,
    depot_km: np.ndarray,
    district_of_block: np.ndarray,
    interval_by_district: Sequence[float],
    speed_kmh: float,
    n_districts: int,
    fleet_by_district: Optional[Sequence[int]] = None,
    per_district: bool = False,
) -> Tuple[UserOutcome, ProviderOutcome]:
    """Batched service: hold demand for C_i, then run one tour per dispatch.

    A user arriving at time t in the window [k*C, (k+1)*C) is collected by the
    dispatch that closes that window, so their wait is that departure minus
    their arrival.  Their in-vehicle time is the distance from the depot to
    their own position in the realised tour, which is where the previous closed
    form was wrong.

    Every user who arrives inside the horizon is served.  The window holding the
    last arrivals closes at (k+1)*C, which can fall past the horizon; that
    dispatch still runs, because a real service does not abandon its final
    batch.  Earlier versions dropped that demand and then divided provider km by
    the shortened span, which gave each service a different denominator and a
    different served population -- an incumbent on a 2.55 h headway was scored
    on 64% of the users that Joint was scored on.

    ``per_district=True`` additionally records each district's own users and
    kilometres on ``users.by_district`` / ``prov.km_by_district``.  The joint
    model minimises the WORST district's cost, not the demand-weighted mean, so
    scoring it on a pooled average measures something it never targeted: a design
    that spends effort protecting a district holding a small share of demand
    looks mediocre on an average and good on a maximum.  Both numbers have to be
    available for the comparison to be about service design rather than about
    which aggregate was chosen.

    ``fleet_by_district`` gives V_i vehicles to district i.  A dispatch waits
    for a free vehicle, so a design whose tour outlasts its own interval builds
    a queue instead of dispatching on schedule for free.  Passing None keeps the
    unlimited-fleet behaviour, which is a bound, not a service.
    """
    users = UserOutcome()
    horizon = float(scenarios.horizon_h)
    prov = ProviderOutcome(horizon_h=horizon)
    depot = np.asarray(depot_km, dtype=float)
    if per_district:
        users.by_district = {d: UserOutcome() for d in range(n_districts)}
        prov.km_by_district = {d: 0.0 for d in range(n_districts)}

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

            n_windows = int(np.ceil(horizon / C))
            n_veh = int(fleet_by_district[d]) if fleet_by_district is not None else 0
            free = [0.0] * n_veh if n_veh > 0 else None

            for w in range(n_windows):
                lo, hi = w * C, (w + 1) * C
                m = (ts >= lo) & (ts < min(hi, horizon))
                if not np.any(m):
                    continue
                batch, arrivals = pts[m], ts[m]
                order, cumulative, total_km = _nn_tour(depot, batch)
                km_this_scenario += total_km

                if free is None:
                    depart = hi
                else:
                    j = int(np.argmin(free))
                    depart = max(hi, free[j])
                    free[j] = depart + total_km / speed_kmh
                # Everything past the scheduled departure is the fleet, not the
                # schedule: the timetable said hi and the vehicle was not back.
                delay = max(depart - hi, 0.0)

                for k, idx in enumerate(order):
                    w = max(depart - arrivals[idx], 0.0)
                    iv = cumulative[k] / speed_kmh
                    users.add(wait=w, invehicle=iv, vehicle_delay=delay, scenario=s)
                    if per_district:
                        users.by_district[d].add(wait=w, invehicle=iv,
                                                 vehicle_delay=delay, scenario=s)
                if per_district:
                    prov.km_by_district[d] += total_km
        prov.add(km_this_scenario)
    return users, prov


def simulate_count_batched(
    scenarios: DemandScenarios,
    depot_km: np.ndarray,
    district_of_block: np.ndarray,
    batch_by_district: Sequence[int],
    speed_kmh: float,
    n_districts: int,
    fleet_by_district: Optional[Sequence[int]] = None,
    per_district: bool = False,
) -> Tuple[UserOutcome, ProviderOutcome]:
    """Dispatch when b orders have accumulated, not when the clock says so.

    This is Carlsson et al.'s own dispatching rule rather than ours.  Inside a
    region his driver runs Bertsimas and Van Ryzin's MTP policy: collect a batch
    of b orders, run a TSP tour through them, serve batches first come first
    served, with b "a tuning parameter".  There is no headway variable anywhere
    in that paper, so evaluating his partition on OUR timetable measures his
    regions under our service.

    Three consequences, all of which the time-triggered simulator gets
    differently:

    * The load per tour is exactly b, so the vehicle capacity is respected by
      construction.  The seat chance constraint that closes his feasible window
      at high demand is an artifact of imposing a clock on his design.
    * The time between dispatches is an OUTPUT, b / lambda_i, so a thin district
      waits longer without anyone choosing that.  What it cannot do is respond to
      how far the district is from the depot or what users' time is worth.
    * There is no schedule to be late for.  A vehicle that has not returned
      simply delays the next batch, so the analogue of a feasibility check is
      stability, busy time over elapsed time below one.

    The final partial batch is dispatched at the horizon rather than abandoned,
    matching simulate_batched: every user who arrives inside the horizon is
    served, so both rules are scored on the same population.
    """
    users = UserOutcome()
    horizon = float(scenarios.horizon_h)
    prov = ProviderOutcome(horizon_h=horizon)
    depot = np.asarray(depot_km, dtype=float)
    if per_district:
        users.by_district = {d: UserOutcome() for d in range(n_districts)}
        prov.km_by_district = {d: 0.0 for d in range(n_districts)}
    prov.dispatches_by_district = {d: 0 for d in range(n_districts)}
    prov.busy_h_by_district = {d: 0.0 for d in range(n_districts)}

    for s in range(len(scenarios)):
        km_this_scenario = 0.0
        pts_all, blk_all = scenarios.scenarios[s], scenarios.block_of[s]
        t_all = scenarios.times[s]

        for d in range(n_districts):
            b = int(batch_by_district[d])
            if b <= 0:
                continue
            in_d = district_of_block[blk_all] == d
            if not np.any(in_d):
                continue
            pts, ts = pts_all[in_d], t_all[in_d]
            order = np.argsort(ts, kind="stable")
            pts, ts = pts[order], ts[order]

            n_veh = int(fleet_by_district[d]) if fleet_by_district is not None else 0
            free = [0.0] * n_veh if n_veh > 0 else None

            for lo in range(0, len(ts), b):
                batch, arrivals = pts[lo:lo + b], ts[lo:lo + b]
                # A batch short of b orders is the remainder at the horizon.
                ready = float(arrivals[-1]) if len(arrivals) == b else horizon
                tour_order, cumulative, total_km = _nn_tour(depot, batch)
                km_this_scenario += total_km
                hours = total_km / speed_kmh

                if free is None:
                    depart = ready
                else:
                    j = int(np.argmin(free))
                    depart = max(ready, free[j])
                    free[j] = depart + hours
                # The batch was complete at `ready`.  Anything after that is the
                # vehicle still being out on the previous tour, which this rule
                # has no mechanism to prevent: nothing schedules its return.
                delay = max(depart - ready, 0.0)

                for k, idx in enumerate(tour_order):
                    users.add(wait=max(depart - arrivals[idx], 0.0),
                              invehicle=cumulative[k] / speed_kmh,
                              vehicle_delay=delay, scenario=s)
                    if per_district:
                        users.by_district[d].add(
                            wait=max(depart - arrivals[idx], 0.0),
                            invehicle=cumulative[k] / speed_kmh,
                            vehicle_delay=delay, scenario=s)
                prov.dispatches_by_district[d] += 1
                prov.busy_h_by_district[d] += hours
                if per_district:
                    prov.km_by_district[d] += total_km
        prov.add(km_this_scenario)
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
