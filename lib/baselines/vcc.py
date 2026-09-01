"""
Depot-origin offline VCC baseline for last-mile service.

SOURCE AND FIDELITY
-------------------
Adapted from Zhang, Jacquillat, Wang and Wang, "Routing Optimization with
Vehicle-Customer Coordination", Management Science 69(11):6876-6897, 2023
(bib key `zhang2023routing`).  In that paper vehicles choose WHERE to meet
customers rather than stopping at fixed points, and its online variant
(O-DAR-VCC, Section 6.1) batches on a 10-SECOND window, re-optimising service to
new and backlogged customers at every epoch.  Its headline finding is that the
gains come from jointly re-optimising upstream operations -- which customers to
serve, in which sequence, with which vehicle -- and not from adjusting stopping
locations downstream.

What is implemented here is ADAPTED, not faithful, and the differences all run
one way:
  - one OFFLINE batch over a horizon of fleet * capacity / Lambda (hours), not
    rolling 10-second epochs;
  - no backlog: a request is accepted or rejected once, where the paper
    re-optimises backlogged customers at every epoch;
  - greedy insertion, not the coordinate-descent MSO-VCC or the subpath-based
    set-partitioning DAR-VCC the paper develops.
Rejection itself IS faithful -- the paper's online policy rejects customers, who
"leave the system" -- but a rejection RATE arising from one multi-hour greedy
batch is an artefact of this adaptation, not a property of the method.  Do not
read results from this module as evidence about what vehicle-customer
coordination is worth.

This baseline models a non-partition, offline vehicle-customer coordination
service where:
  - all passengers originate at the depot
  - only destinations are sampled from the spatial demand distribution
  - vehicles coordinate destination-side dropoff meeting points
  - explicit fleet size and vehicle capacity are enforced
  - deadline-style service feasibility is checked scenario by scenario

It remains adapted to this repository's comparison framework:
  - results are reported through EvaluationResult
  - linehaul and ODD are zero
  - provider cost is derived from executed vehicle travel
  - no dispatch-interval concept is exposed in the reported metrics
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.baselines.base import (
    BETA,
    VEHICLE_SPEED_KMH,
    BaselineMethod,
    EvaluationResult,
    ServiceDesign,
    _centroid_block,
    _get_pos,
    _get_pos_road_aware,
    aggregate_selection_cost,
)
from lib.constants import DEFAULT_FLEET_COST_RATE


@dataclass(frozen=True)
class _Request:
    req_id: int
    dest_block: str
    dest_pos: np.ndarray
    release_h: float
    deadline_h: float
    direct_km: float
    direct_time_h: float


@dataclass(frozen=True)
class _Event:
    req_id: int


@dataclass
class _RouteEval:
    objective: float
    total_distance_km: float
    finish_time_h: float
    events: List[_Event]
    positions: List[np.ndarray]
    depot_wait_h: Dict[int, float]
    drop_walk_h: Dict[int, float]
    invehicle_h: Dict[int, float]


def _project_to_ball(point: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Closest point in the radius-ball around center to point."""
    diff = point - center
    dist = float(np.linalg.norm(diff))
    if dist <= radius or dist < 1e-12:
        return point.copy()
    return center + radius * diff / dist


def _segment_meets_ball(
    prev: np.ndarray,
    nxt: np.ndarray,
    centre: np.ndarray,
    radius: float,
) -> Optional[np.ndarray]:
    """Point of segment [prev, nxt] inside ball(centre, radius), or None.

    Lemma 2 of Zhang et al.: a straight-path solution exists -- the vehicle
    makes no detour at all -- exactly when a feasible stop lies on the segment
    between where the vehicle comes from and where it goes next.  When several
    do, they all cost the vehicle the same, so return the one nearest the
    customer's own location, which minimises the walk at no cost to the route.
    """
    seg = nxt - prev
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq < 1e-18:
        return prev.copy() if float(np.linalg.norm(prev - centre)) <= radius else None
    t = float(np.dot(centre - prev, seg)) / seg_len_sq
    t = max(0.0, min(1.0, t))
    closest = prev + t * seg
    return closest if float(np.linalg.norm(closest - centre)) <= radius else None


def _best_stop_on_circle(
    prev: np.ndarray,
    nxt: np.ndarray,
    centre: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Minimise ||M-prev|| + ||M-nxt|| over the circle ||M-centre|| = radius.

    Lemma 3 of Zhang et al.: when no straight path exists the vehicle detours,
    and at the optimum the customer walks exactly the maximum distance -- the
    stop is ON the walking circle, not merely inside the disk.  (Their other
    binding case, the customer and vehicle arriving together, is a PICKUP
    constraint: the rider must reach the stop before the vehicle does.  Here
    every rider boards at the hub and walks after being set down, so that
    constraint is absent and the walking circle is the only boundary.)

    Solved numerically rather than by their closed form.  Section 3.2 solves the
    single-stop problem in closed form for a vehicle running origin -> stop ->
    destination; here the same geometry recurs at every interior stop of a
    multi-stop route, with prev and nxt themselves being optimised, so a scan
    and refine over the one free angle is both exact to machine precision and
    simpler to keep correct.  The objective is unimodal on each side of the
    circle, so a coarse scan brackets the minimum and golden section closes it.
    """
    # Scalar arithmetic, not numpy calls. This runs millions of times inside the
    # trip enumeration, and on two-element vectors np.linalg.norm costs far more
    # in call overhead than the arithmetic it performs: profiled, it was 93% of
    # the whole set-partitioning path.
    cx, cy = float(centre[0]), float(centre[1])
    px, py = float(prev[0]), float(prev[1])
    nx, ny = float(nxt[0]), float(nxt[1])

    def cost(theta: float) -> float:
        mx = cx + radius * math.cos(theta)
        my = cy + radius * math.sin(theta)
        return math.hypot(mx - px, my - py) + math.hypot(mx - nx, my - ny)

    n_scan = 48
    step = 2.0 * math.pi / n_scan
    scan = np.arange(n_scan) * step
    mxs = cx + radius * np.cos(scan)
    mys = cy + radius * np.sin(scan)
    costs = (np.hypot(mxs - px, mys - py) + np.hypot(mxs - nx, mys - ny))
    i_best = int(np.argmin(costs))
    lo = (i_best - 1) * step
    hi = (i_best + 1) * step

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
    fc, fd = cost(c), cost(d)
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = cost(d)
        if b - a < 1e-12:
            break
    theta = 0.5 * (a + b)
    return np.array([cx + radius * math.cos(theta), cy + radius * math.sin(theta)])


def _optimize_stop_on_segment(
    prev: np.ndarray,
    nxt: np.ndarray,
    anchor: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Exact single-stop optimisation, in the structure of Zhang et al. Section 3.

    Minimises the vehicle's travel ||M-prev|| + ||M-nxt|| -- their SSO-VCC
    objective is the time the vehicle reaches its next point -- subject to the
    rider walking no further than `radius` from `anchor`.

    Two cases, theirs: a straight path when the walking ball meets the segment
    (Lemma 2, zero detour), otherwise a detour whose stop lies on the walking
    circle (Lemma 3).

    This used to project the ANCHOR onto the segment and pull it back into the
    ball. That is exact in the straight-path case and a heuristic in precisely
    the detour case Lemma 3 characterises: it returns the feasible point nearest
    the segment's closest approach to the rider, which is not generally the point
    minimising the vehicle's detour.
    """
    straight = _segment_meets_ball(prev, nxt, anchor, radius)
    if straight is not None:
        return straight
    return _best_stop_on_circle(prev, nxt, anchor, radius)


def _route_anchors(events: Sequence[_Event], request_map: Dict[int, _Request]) -> List[np.ndarray]:
    return [request_map[event.req_id].dest_pos for event in events]


def _optimize_route_positions(
    events: Sequence[_Event],
    request_map: Dict[int, _Request],
    start_pos: np.ndarray,
    max_walk_km: float,
    max_iters: int = 20,
) -> List[np.ndarray]:
    """Coordinate-descent stop-position update for a fixed event sequence."""
    if not events:
        return []

    n = len(events)
    anchors = [request_map[e.req_id].dest_pos for e in events]
    # Zhang et al. Section 4.2 initialise at each customer's own location,
    # M_k^(0) = H_k, which is trivially feasible (zero walk).
    positions = [a.copy() for a in anchors]

    def update(i: int) -> bool:
        """Re-place stop i against its neighbours; True if it moved."""
        prev = positions[i - 1] if i > 0 else start_pos
        nxt = positions[i + 1] if i < n - 1 else start_pos
        new_pos = _optimize_stop_on_segment(prev, nxt, anchors[i], max_walk_km)
        # A tenth of a millimetre. The tolerance was 1e-12 km -- a picometre --
        # so numerical jitter in the circle solve counted as movement and the
        # loop never converged: it ran its full iteration cap every time, at four
        # times the cost and, measured, exactly the same answer.
        if float(np.linalg.norm(new_pos - positions[i])) > 1e-7:
            positions[i] = new_pos
            return True
        return False

    def sweep_algorithm1() -> None:
        for _ in range(max_iters):
            moved = False
            for k in range(n - 1, -1, -1):
                if update(k):
                    moved = True
                for j in range(k + 1, n):
                    if update(j):
                        moved = True
            if not moved:
                break

    # Algorithm 1's structure: a BACKWARD induction outer loop over the visits,
    # each step followed by a FORWARD inner loop re-optimising the tail, because
    # moving visit k can leave visits k+1..K non-optimal.
    #
    # HONEST LIMIT, and it is not their guarantee. Theorem 1 reaches the global
    # optimum from ANY feasible start, because their equation (11) optimises each
    # visit against the tail RE-OPTIMISED as a function of it, Phi(M_k,
    # Xi*(M_k)) -- re-solving the tail for every candidate position of every
    # visit. What is here holds the tail fixed while moving one visit: far
    # cheaper, and a fixed point rather than an optimum.
    #
    # Measured against multi-start SLSQP on 400 random two- and three-stop
    # routes. The plain forward sweep this replaces was short of optimal on 35 of
    # them, by up to 2.06 km; this structure on 28, by up to 0.31 km. Their
    # Section 4.2 warm start -- forward heuristic first, then Algorithm 1 -- was
    # also tried and made it WORSE, 33, which is itself evidence that this is not
    # Theorem 1's algorithm, since under that theorem no feasible start can hurt.
    # Best-of-several-schemes reached 27 at 17x the runtime for a 0.4% objective
    # gain, which is not worth it: this routine runs thousands of times per batch
    # inside the trip enumeration.
    positions = [_project_to_ball(start_pos, a, max_walk_km) for a in anchors]
    sweep_algorithm1()
    return positions


def _evaluate_route(
    events: Sequence[_Event],
    request_map: Dict[int, _Request],
    start_pos: np.ndarray,
    vehicle_capacity: int,
    max_walk_km: float,
    walk_speed_kmh: float,
    vehicle_speed_kmh: float,
    wr: float,
    planning_horizon_h: Optional[float] = None,
) -> Optional[_RouteEval]:
    """
    Evaluate a depot-origin route with coordinated dropoff meeting points.

    Feasibility rules:
      - the route serves at most vehicle_capacity requests
      - dropoff arrival + final walk must meet the request deadline
      - vehicle must be able to return to depot before the planning horizon
    """
    if not events:
        return _RouteEval(
            objective=0.0,
            total_distance_km=0.0,
            finish_time_h=0.0,
            events=[],
            positions=[],
            depot_wait_h={},
            drop_walk_h={},
            invehicle_h={},
        )

    if len(events) > vehicle_capacity:
        return None

    positions = _optimize_route_positions(events, request_map, start_pos, max_walk_km)

    departure_h = max(request_map[event.req_id].release_h for event in events)
    current_pos = start_pos.copy()
    current_time = departure_h
    total_distance = 0.0

    depot_wait: Dict[int, float] = {}
    drop_walk: Dict[int, float] = {}
    invehicle: Dict[int, float] = {}

    for event, stop_pos in zip(events, positions):
        req = request_map[event.req_id]
        travel_km = float(np.linalg.norm(stop_pos - current_pos))
        arrival_h = current_time + travel_km / vehicle_speed_kmh
        total_distance += travel_km

        walk_km = float(np.linalg.norm(stop_pos - req.dest_pos))
        service_h = arrival_h
        arrival_at_dest_h = service_h + walk_km / walk_speed_kmh
        if arrival_at_dest_h > req.deadline_h + 1e-9:
            return None
        depot_wait[event.req_id] = max(0.0, departure_h - req.release_h)
        invehicle[event.req_id] = max(0.0, service_h - departure_h)
        drop_walk[event.req_id] = walk_km / walk_speed_kmh

        current_time = service_h
        current_pos = stop_pos

    return_km = float(np.linalg.norm(start_pos - current_pos))
    return_time_h = return_km / vehicle_speed_kmh
    if planning_horizon_h is not None and current_time + return_time_h > planning_horizon_h + 1e-9:
        return None
    total_distance += return_km
    current_time += return_time_h

    user_time = (
        sum(depot_wait.values())
        + sum(drop_walk.values())
        + sum(invehicle.values())
    )
    objective = total_distance + wr * user_time
    return _RouteEval(
        objective=objective,
        total_distance_km=total_distance,
        finish_time_h=current_time,
        events=list(events),
        positions=positions,
        depot_wait_h=depot_wait,
        drop_walk_h=drop_walk,
        invehicle_h=invehicle,
    )


def _insert_request_events(events: Sequence[_Event], req_id: int) -> List[List[_Event]]:
    """All insertion positions for one depot-origin destination request."""
    base = list(events)
    out: List[List[_Event]] = []
    m = len(base)
    for pick_idx in range(m + 1):
        out.append(base[:pick_idx] + [_Event(req_id)] + base[pick_idx:])
    return out


def _overflow_request_metrics(
    req: _Request,
    start_pos: np.ndarray,
    walk_speed_kmh: float,
) -> Dict[str, float]:
    """A request the coordinated fleet turns away: the user walks from the hub.

    Rejected requests used to be charged a wait of ``planning_horizon_h -
    release_h`` -- held until the end of the offline batch -- plus a dedicated
    round trip by an overflow vehicle. Both are wrong. The planning horizon is a
    SOLVER device, the size of the batch we happen to solve offline
    (fleet * capacity / Lambda), not a service epoch any user experiences; VCC
    departs a route when its riders have arrived, not on a clock. Tying the
    penalty to it made the reported wait a function of a solver parameter, and
    it showed: the wait FELL as demand rose (0.914 h at Lambda=25 down to 0.113 h
    at Lambda=100) purely because the horizon shrank.  The horizon is therefore
    no longer an argument here.

    A turned-away user instead sets off on foot from the hub the moment the
    service declines them, so the penalty is the walk home -- a property of the
    geography, not of the batch size. No vehicle is dispatched, so no provider
    travel is charged either.
    """
    walk_km = float(np.linalg.norm(req.dest_pos - start_pos))
    return {
        "travel_km": 0.0,
        "wait_h": 0.0,
        "drop_walk_h": walk_km / max(walk_speed_kmh, 1e-9),
        "invehicle_h": 0.0,
    }


# Printed once per process: the enumeration bound is a coverage statement, and a
# line per scenario would bury it.
_NEIGHBOUR_NOTICE: List[int] = []


def _enumerate_trips(
    requests: Sequence[_Request],
    start_pos: np.ndarray,
    request_map: Dict[int, _Request],
    vehicle_capacity: int,
    max_walk_km: float,
    walk_speed_kmh: float,
    vehicle_speed_kmh: float,
    wr: float,
    planning_horizon_h: Optional[float],
    neighbours: int,
    trip_budget: int,
) -> Tuple[List[_RouteEval], int, int]:
    """Candidate trips: every feasible ordering of a small set of riders.

    Zhang et al. generate the arcs of their time-space network with a
    label-setting dynamic program that extends subpaths and prunes infeasible
    and dominated ones (Section 5.2), embedding MSO-VCC to place the stops.  A
    vehicle here leaves the hub empty and is empty again on return, so a subpath
    IS a whole trip and the generation reduces to enumerating which riders share
    one, in which order.

    Enumeration is exhaustive within a spatial restriction: a trip may only
    combine a rider with its `neighbours` nearest fellow riders.  Without it the
    count is sum over k <= Q of C(n, k), which at 150 riders in a batch is over
    half a million before a single stop is placed.  The restriction is a
    coverage bound, so the caller is told how many trips it produced; a rider
    whose companions all lie far away still gets its singleton trip, so nobody is
    dropped by it.
    """
    n = len(requests)
    trips: List[_RouteEval] = []

    def evaluate(order: Sequence[_Request]) -> Optional[_RouteEval]:
        return _evaluate_route(
            [_Event(req_id=r.req_id) for r in order],
            request_map, start_pos, vehicle_capacity, max_walk_km,
            walk_speed_kmh, vehicle_speed_kmh, wr, planning_horizon_h,
        )

    for r in requests:
        ev = evaluate([r])
        if ev is not None:
            trips.append(ev)

    if vehicle_capacity < 2 or n < 2:
        return trips, n, neighbours

    # Keep the enumeration inside a budget by shrinking the neighbourhood, not
    # by truncating the trip list: a truncated list would silently withhold whole
    # riders from the model, whereas a smaller neighbourhood only limits WHO may
    # share a vehicle with whom.  Every rider keeps its singleton trip either
    # way, so nobody becomes unservable.  A batch is fleet * capacity riders, so
    # at fleet 50 this is 150 riders and the unrestricted count -- sum over
    # k <= Q of C(n, k) -- is above half a million.
    per_rider = max(1, trip_budget // max(n, 1))
    while neighbours > 2 and (neighbours + neighbours * (neighbours - 1) // 2) > per_rider:
        neighbours -= 1

    dest = np.array([r.dest_pos for r in requests], dtype=float)
    d2 = ((dest[:, None, :] - dest[None, :, :]) ** 2).sum(axis=2)
    near = np.argsort(d2, axis=1)

    import itertools
    seen: set = set()
    for i in range(n):
        pool = [j for j in near[i][1:neighbours + 1] if j != i]
        for size in range(2, min(vehicle_capacity, len(pool) + 1) + 1):
            for combo in itertools.combinations(pool, size - 1):
                idx = tuple(sorted((i,) + combo))
                if idx in seen:
                    continue
                seen.add(idx)
                group = [requests[k] for k in idx]
                # Every visit order: a trip's cost depends on the sequence, and
                # with Q small the orderings are few.
                best = None
                for perm in itertools.permutations(group):
                    ev = evaluate(perm)
                    if ev is not None and (best is None or ev.objective < best.objective):
                        best = ev
                if best is not None:
                    trips.append(best)
    return trips, len(seen) + n, neighbours


def _select_trips_set_packing(
    trips: Sequence[_RouteEval],
    requests: Sequence[_Request],
    fleet_size: int,
    walk_speed_kmh: float,
    start_pos: np.ndarray,
    wr: float,
) -> Optional[Tuple[List[_RouteEval], List[_Request]]]:
    """Choose trips by Zhang et al.'s model (34)-(38); None if Gurobi is absent.

    Their formulation maximises profit over time-space arcs subject to flow
    balance, a packing constraint serving each customer at most once, and a
    fleet budget.  A vehicle here starts empty at the hub and returns empty, so
    every arc runs from the origin node to the destination node and flow balance
    collapses to "use at most |V| of them" -- what remains is the packing
    constraint and the budget, over whole trips.

    Their objective is profit: a fare per served customer, less a cost per unit
    of vehicle time, with serving OPTIONAL.  That option belongs to a platform
    deciding which requests to accept.  There are no fares here and every other
    method in the comparison must serve the demand it is given, so leaving the
    choice open is not a fair adaptation: priced in this harness's units at
    wr = 1, a rider-hour is worth one kilometre of driving, an eight-kilometre
    trip saving four rider-hours is a loss, and a profit-maximising VCC serves
    NOBODY.  That is a correct answer to their objective and a useless one here.

    So serving is required where the fleet can reach: rejection carries a
    penalty large enough to dominate any routing saving, which makes the model
    serve as many riders as the budget allows and only then minimise cost.
    Rejection therefore happens for the reason their online policy rejects --
    no vehicle can take the rider -- rather than for want of a fare.

    A trip costs its vehicle travel plus wr times the time it imposes on its
    riders; a rejected rider costs wr times the walk home, which is what this
    service leaves them to do.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError:
        return None
    if not trips:
        return [], list(requests)

    def walk_home_h(req: _Request) -> float:
        return float(np.linalg.norm(req.dest_pos - start_pos)) / max(walk_speed_kmh, 1e-9)

    trip_cost = []
    for t in trips:
        rider_time = sum(
            t.depot_wait_h.get(r.req_id, 0.0)
            + t.invehicle_h.get(r.req_id, 0.0)
            + t.drop_walk_h.get(r.req_id, 0.0)
            for r in requests if r.req_id in t.depot_wait_h
        )
        trip_cost.append(t.total_distance_km + wr * rider_time)

    # Big enough that no routing saving can pay for abandoning a rider: one
    # rejection must cost more than the most expensive trip in the pool.
    reject_penalty = 10.0 * (max(trip_cost) if trip_cost else 1.0) + 1.0

    try:
        model = gp.Model("dar_vcc_set_packing")
        model.setParam("OutputFlag", 0)
        model.setParam("TimeLimit", 30.0)
        z = model.addVars(len(trips), vtype=GRB.BINARY, name="z")
        by_req: Dict[int, List[int]] = {}
        for u, t in enumerate(trips):
            for rid in t.depot_wait_h:
                by_req.setdefault(rid, []).append(u)
        # (36) as a partition rather than a packing: every rider is either on
        # exactly one trip or explicitly rejected.
        y = model.addVars([r.req_id for r in requests], vtype=GRB.BINARY, name="reject")
        for r in requests:
            us = by_req.get(r.req_id, [])
            model.addConstr(gp.quicksum(z[u] for u in us) + y[r.req_id] == 1)
        # (37): the fleet budget, after flow balance collapses.
        model.addConstr(gp.quicksum(z[u] for u in range(len(trips))) <= int(fleet_size))
        # (34), as a cost: vehicle travel plus rider time, plus the penalty for
        # anyone left to walk.
        model.setObjective(
            gp.quicksum(trip_cost[u] * z[u] for u in range(len(trips)))
            + gp.quicksum((reject_penalty + wr * walk_home_h(r)) * y[r.req_id]
                          for r in requests),
            GRB.MINIMIZE)
        model.optimize()
        if model.SolCount == 0:
            return None
    except gp.GurobiError:
        return None

    chosen = [trips[u] for u in range(len(trips)) if z[u].X > 0.5]
    served_ids = {rid for t in chosen for rid in t.depot_wait_h}
    rejected = [r for r in requests if r.req_id not in served_ids]
    return chosen, rejected


def _choose_best_insertion(
    requests: Sequence[_Request],
    fleet_size: int,
    start_pos: np.ndarray,
    vehicle_capacity: int,
    max_walk_km: float,
    walk_speed_kmh: float,
    vehicle_speed_kmh: float,
    wr: float,
    exact_limit: int,
    planning_horizon_h: Optional[float],
    trip_neighbours: int = 8,
    trip_budget: int = 4000,
    use_set_packing: bool = True,
) -> Tuple[List[_RouteEval], List[_Request]]:
    """
    Solve one offline batch.

    Preferred path is Zhang et al.'s own model: enumerate candidate trips, then
    choose among them by the set-packing formulation (34)-(38).  Greedy
    best-feasible insertion is the FALLBACK, used only when Gurobi is absent or
    the solver returns nothing -- it is not in their paper, and it commits to a
    rider's assignment the moment that rider is considered, which is the
    behaviour their formulation exists to avoid.
    """
    request_map = {req.req_id: req for req in requests}

    if use_set_packing and requests:
        trips, n_considered, used_neighbours = _enumerate_trips(
            requests, start_pos, request_map, vehicle_capacity, max_walk_km,
            walk_speed_kmh, vehicle_speed_kmh, wr, planning_horizon_h,
            trip_neighbours, trip_budget,
        )
        if used_neighbours < trip_neighbours and not _NEIGHBOUR_NOTICE:
            _NEIGHBOUR_NOTICE.append(1)
            print(f"      [vcc] {len(requests)} riders a batch: trip enumeration "
                  f"restricted to the {used_neighbours} nearest companions "
                  f"(asked for {trip_neighbours}) to stay inside "
                  f"{trip_budget} trips")
        picked = _select_trips_set_packing(
            trips, requests, fleet_size, walk_speed_kmh, start_pos, wr,
        )
        if picked is not None:
            return picked

    ordered = sorted(requests, key=lambda r: (r.release_h, r.req_id))
    empty_eval = _evaluate_route(
        [],
        request_map,
        start_pos,
        vehicle_capacity,
        max_walk_km,
        walk_speed_kmh,
        vehicle_speed_kmh,
        wr,
        planning_horizon_h,
    )
    assert empty_eval is not None

    def candidate_insertions(route_eval: _RouteEval, req: _Request) -> List[_RouteEval]:
        candidates: List[_RouteEval] = []
        for cand_events in _insert_request_events(route_eval.events, req.req_id):
            cand_eval = _evaluate_route(
                cand_events,
                request_map,
                start_pos,
                vehicle_capacity,
                max_walk_km,
                walk_speed_kmh,
                vehicle_speed_kmh,
                wr,
                planning_horizon_h,
            )
            if cand_eval is not None:
                candidates.append(cand_eval)
        return candidates

    if len(ordered) <= exact_limit:
        best_routes: Optional[List[_RouteEval]] = None
        best_score: Optional[Tuple[int, float]] = None
        best_rejected: List[_Request] = []

        def dfs(idx: int, routes: List[_RouteEval], rejected: List[_Request]) -> None:
            nonlocal best_routes, best_score, best_rejected
            if idx == len(ordered):
                served = len(ordered) - len(rejected)
                total_obj = sum(r.objective for r in routes)
                total_obj += sum(
                    (
                        overflow["travel_km"]
                        + wr * (
                            overflow["wait_h"]
                            + overflow["drop_walk_h"]
                            + overflow["invehicle_h"]
                        )
                    )
                    for req in rejected
                    for overflow in [
                        _overflow_request_metrics(req, start_pos, walk_speed_kmh)
                    ]
                )
                score = (served, -total_obj)
                if best_score is None or score > best_score:
                    best_score = score
                    best_routes = [
                        _evaluate_route(
                            route.events,
                            request_map,
                            start_pos,
                            vehicle_capacity,
                            max_walk_km,
                            walk_speed_kmh,
                            vehicle_speed_kmh,
                            wr,
                            planning_horizon_h,
                        )
                        for route in routes
                    ]
                    best_routes = [r if r is not None else empty_eval for r in best_routes]
                    best_rejected = list(rejected)
                return

            req = ordered[idx]
            inserted = False
            seen_empty = False
            for vidx, route in enumerate(routes):
                if not route.events:
                    if seen_empty:
                        continue
                    seen_empty = True
                for cand in candidate_insertions(route, req):
                    inserted = True
                    new_routes = list(routes)
                    new_routes[vidx] = cand
                    dfs(idx + 1, new_routes, rejected)
            if not inserted:
                dfs(idx + 1, routes, rejected + [req])

        dfs(0, [empty_eval for _ in range(fleet_size)], [])
        return best_routes or [empty_eval for _ in range(fleet_size)], best_rejected

    routes = [empty_eval for _ in range(fleet_size)]
    rejected: List[_Request] = []
    for req in ordered:
        best_vehicle: Optional[int] = None
        best_eval: Optional[_RouteEval] = None
        best_delta = float("inf")
        seen_empty = False
        for vidx, route in enumerate(routes):
            if not route.events:
                if seen_empty:
                    continue
                seen_empty = True
            for cand in candidate_insertions(route, req):
                delta = cand.objective - route.objective
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_vehicle = vidx
                    best_eval = cand
        if best_vehicle is None or best_eval is None:
            rejected.append(req)
        else:
            routes[best_vehicle] = best_eval
    return routes, rejected


def _sample_requests(
    geodata,
    prob_dict: Dict[str, float],
    Lambda: float,
    planning_horizon_h: float,
    deadline_slack_h: float,
    depot_id: str,
    rng: np.random.Generator,
) -> List[_Request]:
    """Sample one offline batch of depot-origin last-mile requests."""
    block_ids = geodata.short_geoid_list
    probs = np.array([prob_dict.get(b, 0.0) for b in block_ids], dtype=float)
    probs = probs / max(float(probs.sum()), 1e-12)
    n_requests = int(rng.poisson(Lambda * planning_horizon_h))
    if n_requests <= 0:
        return []

    veh_speed = VEHICLE_SPEED_KMH
    requests: List[_Request] = []
    depot_pos = np.array(_get_pos_road_aware(geodata, depot_id), dtype=float) / 1000.0
    for req_id in range(n_requests):
        dest_idx = int(rng.choice(len(block_ids), p=probs))
        dest_block = block_ids[dest_idx]
        dest_pos = np.array(_get_pos_road_aware(geodata, dest_block), dtype=float) / 1000.0
        direct_km = float(np.linalg.norm(dest_pos - depot_pos))
        direct_time_h = direct_km / veh_speed
        release_h = float(rng.uniform(0.0, planning_horizon_h))
        deadline_h = release_h + direct_time_h + deadline_slack_h
        requests.append(
            _Request(
                req_id=req_id,
                dest_block=dest_block,
                dest_pos=dest_pos,
                release_h=release_h,
                deadline_h=deadline_h,
                direct_km=direct_km,
                direct_time_h=direct_time_h,
            )
        )
    return requests


def _scenario_metrics(
    route_evals: Sequence[_RouteEval],
    rejected: Sequence[_Request],
    requests: Sequence[_Request],
    start_pos: np.ndarray,
    planning_horizon_h: float,
    walk_speed_kmh: float,
) -> Dict[str, float]:
    """Aggregate one scenario into shared evaluation metrics."""
    n_requests = len(requests)
    if n_requests == 0:
        return {
            "wait_h": 0.0,
            "walk_h": 0.0,
            "invehicle_h": 0.0,
            "travel_km": 0.0,
        }

    req_by_id = {req.req_id: req for req in requests}
    total_wait = 0.0
    total_walk = 0.0
    total_invehicle = 0.0
    total_travel_km = 0.0

    for route in route_evals:
        total_travel_km += route.total_distance_km
        for req_id in route.depot_wait_h:
            total_wait += route.depot_wait_h.get(req_id, 0.0)
            total_walk += route.drop_walk_h.get(req_id, 0.0)
            total_invehicle += route.invehicle_h.get(req_id, 0.0)

    for req in rejected:
        overflow = _overflow_request_metrics(req, start_pos, walk_speed_kmh)
        total_travel_km += overflow["travel_km"]
        total_wait += overflow["wait_h"]
        total_walk += overflow["drop_walk_h"]
        total_invehicle += overflow["invehicle_h"]

    # Defensive accounting if a request somehow never appears in either set.
    accounted = set()
    for route in route_evals:
        accounted.update(route.depot_wait_h.keys())
    accounted.update(req.req_id for req in rejected)
    for req_id, req in req_by_id.items():
        if req_id in accounted:
            continue
        overflow = _overflow_request_metrics(req, start_pos, walk_speed_kmh)
        total_travel_km += overflow["travel_km"]
        total_wait += overflow["wait_h"]
        total_walk += overflow["drop_walk_h"]
        total_invehicle += overflow["invehicle_h"]

    return {
        "wait_h": total_wait / n_requests,
        "walk_h": total_walk / n_requests,
        "invehicle_h": total_invehicle / n_requests,
        "travel_km": total_travel_km,
    }


class VCC(BaselineMethod):
    """
    Depot-origin last-mile VCC baseline adapted from Zhang et al. (2023).

    The design step specifies service parameters only. Actual assignment and
    destination-side coordination and routing are solved per scenario in
    custom_simulate().
    """

    def __init__(
        self,
        fleet_size: Optional[int] = None,
        fleet_size_grid: Optional[list] = None,
        vehicle_capacity: int = 3,
        max_walk_km: float = 0.3,
        max_walk_grid: Optional[list] = None,
        deadline_slack_h: float = 0.5,
        walk_speed_kmh: float = 5.0,
        vehicle_speed_kmh: float = VEHICLE_SPEED_KMH,
        planning_horizon_h: Optional[float] = None,
        n_scenarios: int = 40,
        max_exact_requests: int = 4,
        random_seed: int = 42,
    ):
        self.fleet_size = None if fleet_size is None else int(fleet_size)
        self.fleet_size_grid = (
            tuple(int(f) for f in fleet_size_grid)
            if fleet_size_grid is not None else None
        )
        self.max_walk_grid = (
            tuple(float(w) for w in max_walk_grid)
            if max_walk_grid is not None else None
        )
        self.vehicle_capacity = int(vehicle_capacity)
        self.max_walk_km = float(max_walk_km)
        self.deadline_slack_h = float(deadline_slack_h)
        self.walk_speed_kmh = float(walk_speed_kmh)
        self.vehicle_speed_kmh = float(vehicle_speed_kmh)
        self.planning_horizon_h = planning_horizon_h
        self.n_scenarios = int(n_scenarios)
        self.max_exact_requests = int(max_exact_requests)
        self.random_seed = int(random_seed)

    def _planning_horizon(self, Lambda: float, fleet_size: int) -> float:
        if self.planning_horizon_h is not None:
            return float(self.planning_horizon_h)
        # Size the offline batch so expected requests are on the order of the
        # coordinated fleet's instantaneous carrying capacity.
        return max(
            1e-3,
            (fleet_size * self.vehicle_capacity) / max(Lambda, 1e-9),
        )

    def design(
        self,
        geodata,
        prob_dict: Dict[str, float],
        Omega_dict,
        J_function: Callable,
        num_districts: int,
        Lambda: float = 1.0,
        wr: float = 1.0,
        wv: float = 10.0,
        **kwargs,
    ) -> ServiceDesign:
        """Create a non-partition DAR-VCC service template."""
        block_ids = geodata.short_geoid_list
        depot_id = _centroid_block(geodata, block_ids)
        fleet_size = (
            int(self.fleet_size)
            if self.fleet_size is not None
            else int(num_districts)
        )
        horizon_h = self._planning_horizon(Lambda, fleet_size)
        metadata = {
            "fleet_size": fleet_size,
            "vehicle_capacity": self.vehicle_capacity,
            "max_walk_km": self.max_walk_km,
            "deadline_slack_h": self.deadline_slack_h,
            "walk_speed_kmh": self.walk_speed_kmh,
            "vehicle_speed_kmh": self.vehicle_speed_kmh,
            "planning_horizon_h": horizon_h,
            "n_scenarios": self.n_scenarios,
            "max_exact_requests": self.max_exact_requests,
            "random_seed": self.random_seed,
            "overflow_mode": "direct_at_horizon",
        }
        return ServiceDesign(
            name="VCC",
            assignment=None,
            depot_id=depot_id,
            district_roots=[],
            dispatch_intervals={},
            district_routes={},
            service_mode="vcc",
            service_metadata=metadata,
        )

    def _simulate_one_scenario(
        self,
        design: ServiceDesign,
        geodata,
        prob_dict: Dict[str, float],
        Lambda: float,
        wr: float,
        rng: np.random.Generator,
    ) -> Dict[str, float]:
        meta = design.service_metadata
        fleet_size = int(meta["fleet_size"])
        horizon_h = float(meta["planning_horizon_h"])
        requests = _sample_requests(
            geodata,
            prob_dict,
            Lambda,
            horizon_h,
            float(meta["deadline_slack_h"]),
            design.depot_id,
            rng,
        )
        if not requests:
            return {
                "wait_h": 0.0,
                "walk_h": 0.0,
                "invehicle_h": 0.0,
                "travel_km": 0.0,
            }

        start_pos = np.array(_get_pos_road_aware(geodata, design.depot_id), dtype=float) / 1000.0
        routes, rejected = _choose_best_insertion(
            requests=requests,
            fleet_size=fleet_size,
            start_pos=start_pos,
            vehicle_capacity=int(meta["vehicle_capacity"]),
            max_walk_km=float(meta["max_walk_km"]),
            walk_speed_kmh=float(meta["walk_speed_kmh"]),
            vehicle_speed_kmh=float(meta["vehicle_speed_kmh"]),
            wr=wr,
            exact_limit=int(meta["max_exact_requests"]),
            planning_horizon_h=horizon_h,
        )
        return _scenario_metrics(routes, rejected, requests, start_pos, horizon_h,
                                 float(meta["walk_speed_kmh"]))

    def _simulate_one_config(
        self,
        design: ServiceDesign,
        geodata,
        prob_dict: Dict[str, float],
        Lambda: float,
        wr: float,
        fleet_cost_rate: float,
        fleet_override: int,
        walk_override: Optional[float] = None,
    ) -> EvaluationResult:
        """Run VCC simulation with fleet size and walk tolerance overrides."""
        import copy
        mod_design = copy.deepcopy(design)
        mod_design.service_metadata["fleet_size"] = fleet_override
        mod_design.service_metadata["planning_horizon_h"] = self._planning_horizon(
            Lambda, fleet_override,
        )
        if walk_override is not None:
            mod_design.service_metadata["max_walk_km"] = walk_override

        meta = mod_design.service_metadata
        rng = np.random.default_rng(int(meta.get("random_seed", self.random_seed)))
        scenario_stats = [
            self._simulate_one_scenario(mod_design, geodata, prob_dict, Lambda, wr, rng)
            for _ in range(int(meta.get("n_scenarios", self.n_scenarios)))
        ]

        avg_wait = float(np.mean([s["wait_h"] for s in scenario_stats]))
        avg_walk = float(np.mean([s["walk_h"] for s in scenario_stats]))
        avg_invehicle = float(np.mean([s["invehicle_h"] for s in scenario_stats]))
        total_user_time = avg_wait + avg_walk + avg_invehicle

        raw_avg_travel_km = float(np.mean([s["travel_km"] for s in scenario_stats]))
        horizon_h = float(meta["planning_horizon_h"])
        in_district_cost = raw_avg_travel_km / max(horizon_h, 1e-9)
        total_travel_cost = in_district_cost
        fleet_size_metric = raw_avg_travel_km / (
            float(meta["vehicle_speed_kmh"]) * max(horizon_h, 1e-9)
        )

        provider_cost = total_travel_cost + fleet_cost_rate * fleet_override
        user_cost = wr * total_user_time
        total_cost = provider_cost + user_cost

        return EvaluationResult(
            name="VCC",
            avg_wait_time=avg_wait,
            avg_invehicle_time=avg_invehicle,
            avg_walk_time=avg_walk,
            total_user_time=total_user_time,
            linehaul_cost=0.0,
            in_district_cost=in_district_cost,
            total_travel_cost=total_travel_cost,
            fleet_size=fleet_size_metric,
            raw_fleet_size=fleet_override,
            avg_dispatch_interval=horizon_h,
            odd_cost=0.0,
            provider_cost=provider_cost,
            user_cost=user_cost,
            total_cost=total_cost,
        )

    def custom_simulate(
        self,
        design: ServiceDesign,
        geodata,
        prob_dict: Dict[str, float],
        Omega_dict,
        J_function: Callable,
        Lambda: float,
        wr: float,
        wv: float,
        fleet_cost_rate: float = DEFAULT_FLEET_COST_RATE,
    ) -> EvaluationResult:
        """Scenario-by-scenario offline DAR-VCC simulation."""
        if design.service_mode != "vcc":
            raise ValueError("VCC.custom_simulate requires a VCC service design.")

        if self.fleet_size_grid is not None:
            walk_candidates = self.max_walk_grid or (self.max_walk_km,)
            best_result = None
            best_sel = float("inf")
            for f_cap in self.fleet_size_grid:
                for walk_km in walk_candidates:
                    result = self._simulate_one_config(
                        design, geodata, prob_dict, Lambda, wr,
                        fleet_cost_rate, f_cap, walk_override=float(walk_km),
                    )
                    sel_cost = aggregate_selection_cost(result, Lambda, wr)
                    if sel_cost < best_sel:
                        best_sel = sel_cost
                        best_result = result
            if best_result is None:
                raise RuntimeError("No VCC config candidate produced a result.")
            return best_result

        # Original single-fleet path
        meta = design.service_metadata
        rng = np.random.default_rng(int(meta.get("random_seed", self.random_seed)))
        scenario_stats = [
            self._simulate_one_scenario(design, geodata, prob_dict, Lambda, wr, rng)
            for _ in range(int(meta.get("n_scenarios", self.n_scenarios)))
        ]

        avg_wait = float(np.mean([s["wait_h"] for s in scenario_stats]))
        avg_walk = float(np.mean([s["walk_h"] for s in scenario_stats]))
        avg_invehicle = float(np.mean([s["invehicle_h"] for s in scenario_stats]))
        total_user_time = avg_wait + avg_walk + avg_invehicle

        raw_avg_travel_km = float(np.mean([s["travel_km"] for s in scenario_stats]))
        horizon_h = float(meta["planning_horizon_h"])
        in_district_cost = raw_avg_travel_km / max(horizon_h, 1e-9)
        linehaul_cost = 0.0
        odd_cost = 0.0
        total_travel_cost = in_district_cost
        fleet_size = raw_avg_travel_km / (
            float(meta["vehicle_speed_kmh"]) * max(horizon_h, 1e-9)
        )
        raw_fleet_size = int(meta["fleet_size"])
        avg_dispatch_interval = horizon_h

        provider_cost = total_travel_cost + fleet_cost_rate * raw_fleet_size
        user_cost = wr * total_user_time
        total_cost = provider_cost + user_cost

        return EvaluationResult(
            name="VCC",
            avg_wait_time=avg_wait,
            avg_invehicle_time=avg_invehicle,
            avg_walk_time=avg_walk,
            total_user_time=total_user_time,
            linehaul_cost=linehaul_cost,
            in_district_cost=in_district_cost,
            total_travel_cost=total_travel_cost,
            fleet_size=fleet_size,
            raw_fleet_size=raw_fleet_size,
            avg_dispatch_interval=avg_dispatch_interval,
            odd_cost=odd_cost,
            provider_cost=provider_cost,
            user_cost=user_cost,
            total_cost=total_cost,
        )

    def evaluate(
        self,
        design: ServiceDesign,
        geodata,
        prob_dict: Dict[str, float],
        Omega_dict,
        J_function: Callable,
        Lambda: float,
        wr: float,
        wv: float,
        fleet_cost_rate: float = DEFAULT_FLEET_COST_RATE,
        beta: float = BETA,
        road_network=None,
    ) -> EvaluationResult:
        """Keep evaluate() consistent with the experiment-time simulation."""
        return self.custom_simulate(
            design,
            geodata,
            prob_dict,
            Omega_dict,
            J_function,
            Lambda,
            wr,
            wv,
            fleet_cost_rate,
        )


ZhangEtAl2023 = VCC
