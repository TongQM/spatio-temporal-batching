"""
Base classes and shared evaluation logic for baseline service designs.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from lib.constants import DEFAULT_FLEET_COST_RATE, TSP_TRAVEL_DISCOUNT
from lib.crn import DemandScenarios, summarize
from lib.fleet_sizing import lambda_bar, optimal_fleet_from_moments
from lib.geometry import nn_tour, nn_tour_length
from lib.moments import bhh_alpha, district_moments, round_trip_linehaul

BETA = 0.7120          # BHH constant
from lib.constants import VEHICLE_SPEED_KMH   # physical speed (km/h), NOT the wv cost weight


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ServiceDesign:
    """Fully describes a service design produced by a baseline method."""
    name: str
    # N×N binary matrix: assignment[j, i] = 1 iff block j is in district i.
    # Non-partition modes may leave this unset and rely on service_metadata.
    assignment: Optional[np.ndarray] = None
    depot_id: str = ""
    district_roots: List[str] = field(default_factory=list)
    # root → C* (hours), the per-vehicle dispatch headway
    dispatch_intervals: Dict[str, float] = field(default_factory=dict)
    # root → V_i, the vehicles the model's binary search assigns to the
    # district.  Populated by evaluate_design.  The simulator needs it: without
    # it every batched service dispatches on schedule for free, which is a
    # bound rather than a service, and the binary search itself goes unchecked.
    vehicles_by_district: Dict[str, int] = field(default_factory=dict)
    # root → fixed-route ordering (list of global block indices in visit order)
    district_routes: Dict[str, List[int]] = field(default_factory=dict)
    # High-level mode tag so non-partition designs do not have to fake districts.
    service_mode: str = "partition"
    # Mode-specific metadata for evaluators / visualizers.
    service_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """
    Cost/performance breakdown matching the comparison table:

    User performance
    ----------------
    avg_wait_time      : average wait time per rider (hours); T/2
    avg_invehicle_time : average in-vehicle transit time per rider (hours)
    avg_walk_time      : average walk time per rider (hours); non-zero only for FR
    total_user_time    : avg_wait + avg_invehicle + avg_walk (hours)

    Provider performance
    --------------------
    linehaul_cost      : Σ K_i / T_i  (amortised, per-district weighted)
    in_district_cost   : Σ (in-district tour) / discount / T_i  (weighted)
    total_travel_cost  : linehaul_cost + in_district_cost
    fleet_size         : amortized fleet requirement / average active vehicles
    raw_fleet_size     : effective fleet count used for fixed fleet cost
    avg_dispatch_interval : demand-weighted mean T* across districts (hours)

    Aggregates
    ----------
    odd_cost           : Σ F_i / T_i  (ODD operating cost)
    provider_cost      : linehaul + in_district + odd + fixed fleet cost
    user_cost          : wr * total_user_time (weighted by demand)
    total_cost         : provider_cost + user_cost
    """
    name: str

    # --- User performance ---
    avg_wait_time: float          # hours
    avg_invehicle_time: float     # hours
    avg_walk_time: float          # hours (0 for non-FR modes)
    total_user_time: float        # hours

    # --- Provider performance ---
    linehaul_cost: float
    in_district_cost: float
    total_travel_cost: float
    fleet_size: float
    raw_fleet_size: int
    avg_dispatch_interval: float  # hours

    # --- Aggregates ---
    odd_cost: float
    provider_cost: float
    user_cost: float
    total_cost: float

    # --- Monte Carlo error (optional; defaulted, so must stay last) ---
    # Populated when the evaluator retains per-scenario replicates.  Without
    # these, a gap between two modes cannot be distinguished from sampling
    # noise; use crn.Estimate.separated_from() before claiming one mode wins.
    # None means "not computed by this evaluator", which is different from 0.0
    # meaning "no sampling noise". Only base.py retains per-scenario replicates;
    # the other evaluators leave these unset.
    #
    # in_district_cost_se covers ONLY the in-district term, which is the sole
    # stochastic component: linehaul, ODD and T are design constants, and the
    # fleet term is deterministic while fleet_cost_rate is 0. It is therefore
    # equal to SE(provider_cost) under the shipped default but NOT under a
    # nonzero fleet_cost_rate, so it is not named provider_cost_se.
    in_district_cost_se: Optional[float] = None
    n_scenarios: Optional[int] = None

    # --- The grid the selector chose from (sweep wrappers only) ------------
    # One entry per screened-in candidate, enough to re-score the same grid
    # under a DIFFERENT selection rule without re-solving anything.  The paper
    # optimises a per-rider objective while the cross-method comparison scores
    # what a provider pays; keeping the grid means both panels come from one
    # run instead of the reader having to take one rule on trust.
    selection_candidates: Optional[List[Dict[str, Any]]] = None

    # What Proposition thm:fleet_lb asked for, when the evaluated fleet was
    # sized from the realised tours instead.  Kept so the gap between the
    # model's closed-form rule and what the service actually needs is a number
    # in the output rather than a thing to rediscover.
    model_raw_fleet_size: Optional[int] = None

    # True when no combo in the swept grid fits the vehicle capacity, so the
    # reported row is the least-overloaded infeasible design rather than a
    # service anyone could run.  Always set by the sweep wrappers, so a missing
    # value means "not screened", never "feasible".
    capacity_infeasible: Optional[bool] = None
    capacity_max_load: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "user": {
                "avg_wait_time_h":       round(self.avg_wait_time, 6),
                "avg_invehicle_time_h":  round(self.avg_invehicle_time, 6),
                "avg_walk_time_h":       round(self.avg_walk_time, 6),
                "total_user_time_h":     round(self.total_user_time, 6),
                "user_cost":             round(self.user_cost, 6),
            },
            "provider": {
                "linehaul_cost":         round(self.linehaul_cost, 6),
                "in_district_cost":      round(self.in_district_cost, 6),
                "total_travel_cost":     round(self.total_travel_cost, 6),
                "odd_cost":              round(self.odd_cost, 6),
                "fleet_size":            round(self.fleet_size, 4),
                "raw_fleet_size":        int(self.raw_fleet_size),
                "in_district_cost_se":   (None if self.in_district_cost_se is None
                                          else float(self.in_district_cost_se)),
                "n_scenarios":           (None if self.n_scenarios is None
                                          else int(self.n_scenarios)),
                "avg_dispatch_interval_h": round(self.avg_dispatch_interval, 6),
                "provider_cost":         round(self.provider_cost, 6),
            },
            "total_cost": round(self.total_cost, 6),
        }


def aggregate_selection_cost(result: "EvaluationResult", Lambda: float, wr: float) -> float:
    """Aggregate cost used to select a best design from a hyperparameter grid.

    This is the 'aggregate convention' documented in
    .claude/rules/baseline_sweep.md: provider cost plus rider time cost summed
    over all riders (wr * total_user_time * Lambda). It is a post-hoc selection
    rule, not part of any baseline's own optimization objective.

    Single source of truth — used by the OD/VCC internal fleet-grid sweeps and
    the script-side best-of-grid wrappers alike, so a future change (e.g.
    multiplying provider cost by wv) lands everywhere at once.
    """
    return result.provider_cost + wr * result.total_user_time * Lambda


def per_rider_selection_cost(result: "EvaluationResult", wr: float) -> float:
    """The paper's own objective: provider cost plus ONE rider's time cost.

    equ:detailobjective weights user cost per rider -- ``w_r C_i`` is the worst
    wait a single user faces -- and Section 2 defends that as fairness, not as a
    normalisation to be undone.  Lambda therefore does not appear here.

    This is NOT interchangeable with aggregate_selection_cost.  As Lambda grows,
    the aggregate rule weights user time by a further factor of the district's
    arrival rate, so the two rules want very different intervals: on Pittsburgh
    at Lambda=100, wr=10 the aggregate rule picks T=0.200 h where the per-rider
    rule is content with T=0.336 h.  A method whose interval comes from the
    per-rider objective is at a disadvantage when scored by the aggregate rule,
    and reporting only one of the two hides that.  Report both.
    """
    return result.provider_cost + wr * result.total_user_time


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class BaselineMethod(ABC):
    @abstractmethod
    def design(
        self,
        geodata,
        prob_dict: Dict[str, float],
        Omega_dict: Dict[str, np.ndarray],
        J_function: Callable[[np.ndarray], float],
        num_districts: int,
        **kwargs,
    ) -> ServiceDesign: ...

    @abstractmethod
    def evaluate(
        self,
        design: ServiceDesign,
        geodata,
        prob_dict: Dict[str, float],
        Omega_dict: Dict[str, np.ndarray],
        J_function: Callable[[np.ndarray], float],
        Lambda: float,
        wr: float,
        wv: float,
        fleet_cost_rate: float = DEFAULT_FLEET_COST_RATE,
        beta: float = BETA,
        road_network=None,
    ) -> EvaluationResult:
        """
        road_network=None  → BHH/Euclidean approximation (synthetic).
        road_network=RoadNetwork → TSP on actual road distances (real cities).
        """


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _newton_T_star(
    K_i: float,
    F_i: float,
    alpha_i: float,
    wr: float,
    wv: float,
    discount: float = TSP_TRAVEL_DISCOUNT,
    T_min: float = 1e-3,
    T_max: float = 24.0,
    speed_kmh: float = VEHICLE_SPEED_KMH,
    *,
    Lambda: Optional[float] = None,
    mass: Optional[float] = None,
    chance_eps: Optional[float] = None,
    vehicle_capacity: Optional[float] = None,
) -> float:
    """Newton's method for optimal T* (dispatch interval) for one district.

    When the chance-constraint inputs are supplied, the unconstrained minimiser
    is clipped by the capacity constraint, exactly as lib/algorithm.py does for
    the joint methods.  Without this, Spatial-only optimised unconstrained while
    Joint was clipped, so our own method was handicapped by a constraint the
    model applies to both.  See appendix:evalPhi step 2: the capacity constraint
    bounds C_i alone (V_i cancels from the per-vehicle load), so the constrained
    optimum sits on the boundary whenever the unconstrained one exceeds it.
    """
    alpha_provider = alpha_i / discount if discount else alpha_i
    c_min, c_max = math.sqrt(T_min), math.sqrt(T_max)

    def g_prime(c):
        # alpha_i * c is the TOUR IN KM, so the rider travel term must be
        # divided by a speed to become a time.  It used to be divided by wv,
        # which is a cost weight pinned to 1.0, leaving kilometres to be added
        # to the wait term's hours.
        return (-2.0 * (K_i + F_i) * c ** -3
                - alpha_provider * c ** -2
                + wr * alpha_i / speed_kmh
                + 2.0 * wr * c)

    def g_double_prime(c):
        return (6.0 * (K_i + F_i) * c ** -4
                + 2.0 * alpha_provider * c ** -3
                + 2.0 * wr)

    c = math.sqrt(max(T_min, min(T_max, wv / wr))) if wr > 0 else math.sqrt(T_min + 1.0)
    for _ in range(30):
        gp_ = g_prime(c)
        gpp = g_double_prime(c)
        if abs(gp_) < 1e-9 or gpp == 0:
            break
        c_new = max(c_min, min(c - gp_ / gpp, c_max))
        if abs(c_new - c) < 1e-10:
            c = c_new
            break
        c = c_new

    T_star = c ** 2

    # appendix:evalPhi step 2 -- the capacity chance constraint bounds C_i alone,
    # because V_i cancels from the per-vehicle load lambda_i = Lambda * C_i * mass.
    # Only a shorter headway satisfies it, so the constrained optimum sits on the
    # boundary when the unconstrained minimiser exceeds it.
    if (Lambda is not None and mass is not None and chance_eps is not None
            and vehicle_capacity is not None and Lambda > 0 and mass > 0):
        cap_bound = lambda_bar(vehicle_capacity, chance_eps) / (Lambda * mass)
        if T_star > cap_bound:
            T_star = max(cap_bound, T_min)
    return T_star


def _get_pos(geodata, block_id: str) -> Tuple[float, float]:
    """(x, y) in metres; works for both GeoData and synthetic ToyGeoData."""
    if hasattr(geodata, 'pos') and geodata.pos is not None:
        return geodata.pos[block_id]
    if hasattr(geodata, 'block_to_coord') and hasattr(geodata, 'short_geoid_list'):
        idx = geodata.short_geoid_list.index(block_id)
        row, col = geodata.block_to_coord[idx]
        return float(col) * 1000.0, float(row) * 1000.0
    raise AttributeError(f"geodata has no 'pos' for block '{block_id}'")


def _get_pos_road_aware(geodata, block_id: str) -> Tuple[float, float]:
    """(x, y) in metres, MDS-embedded so Euclidean distance ≈ road km when
    a road-distance matrix is attached. Falls back to ``_get_pos`` (Euclidean
    EPSG:2163 metres) otherwise.

    Use this in baseline routing helpers (Multi-FR, Temporal-only) that compute
    pairwise distances via ``np.linalg.norm`` and want road-aware behaviour
    automatically.
    """
    pos_road = getattr(geodata, "pos_road_km", None)
    if pos_road is not None and block_id in pos_road:
        x_km, y_km = pos_road[block_id]
        return x_km * 1000.0, y_km * 1000.0
    return _get_pos(geodata, block_id)


# Moved to lib/moments.py so the definition is decided once.  Kept as an alias
# because carlsson.py and evaluate_design both import this name.
_bhh_alpha = bhh_alpha


def _centroid_block(geodata, block_ids: List[str]) -> str:
    """Block closest to the geographic centroid of a set of blocks."""
    positions = np.array([_get_pos(geodata, b) for b in block_ids])
    centroid = positions.mean(axis=0)
    dist = np.linalg.norm(positions - centroid, axis=1)
    return block_ids[int(np.argmin(dist))]


# ---------------------------------------------------------------------------
# Core shared evaluation
# ---------------------------------------------------------------------------

# The nearest-neighbour tour now lives in lib/geometry.py.  It was implemented
# three times -- here twice and again in lib/sim_metrics.py -- and the copies
# agreed exactly on 300 random instances, so they were duplication rather than
# three deliberate conventions.  Tour length feeds provider cost, in-vehicle
# time, the BHH calibration and the return-time constraint, so a change made to
# one copy and not the others would move some services' numbers and not others,
# and the comparison would quietly stop being like-for-like.  These names are
# kept as aliases because callers and tests refer to them.
_nn_tsp_route = nn_tour
_nn_tsp_length = nn_tour_length


def _effective_fleet_size(
    route_km: float,
    dispatch_interval_h: float,
    speed_kmh: float = VEHICLE_SPEED_KMH,
    *,
    K_i: float | None = None,
    mass: float | None = None,
    sqrt_integral: float | None = None,
    Lambda: float | None = None,
    beta: float = BETA,
    chance_eps: float | None = None,
    vehicle_capacity: float | None = None,
) -> int:
    """Vehicles needed to sustain a district's dispatch schedule.

    Two regimes, and the first is preferred:

    * When the chance-constraint inputs are supplied, defer to
      ``lib.fleet_sizing.optimal_fleet_from_moments``, which implements the
      model's own rule (Proposition thm:fleet_lb): the smallest integer V_i
      satisfying the capacity and return-time chance constraints, found by
      binary search.  This is what real_case uses, and it is the rule the paper
      proves.

    * Otherwise fall back to the utilisation proxy ceil(route / (speed * T)).
      The proxy is not the model's rule and can disagree materially: on the HCT
      case it gave 3 vehicles where the chance constraints require 5.  It is
      retained only for callers that cannot supply the demand moments.
    """
    if speed_kmh <= 1e-12 or dispatch_interval_h <= 1e-12:
        return 0

    if None not in (K_i, mass, sqrt_integral, Lambda, chance_eps, vehicle_capacity):
        V_i, _T, _info = optimal_fleet_from_moments(
            C_star=float(dispatch_interval_h), K_i=float(K_i), mass=float(mass),
            sqrt_integral=float(sqrt_integral), Lambda=float(Lambda), beta=float(beta),
            speed=float(speed_kmh), eps=float(chance_eps), Q=float(vehicle_capacity),
        )
        return int(V_i)

    if route_km <= 1e-12:
        return 0
    cont_fleet = route_km / (speed_kmh * dispatch_interval_h)
    return int(math.ceil(max(cont_fleet - 1e-12, 0.0)))


def simulate_design(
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
    discount: float = TSP_TRAVEL_DISCOUNT,
    walk_time_override: float = 0.0,
    tour_km_overrides: Optional[Dict[str, float]] = None,
    n_scenarios: int = 500,
    resolution: int = 100,
    demand_scenarios: Optional[DemandScenarios] = None,
    # Vehicle speed used for every time conversion here: fleet sizing, ride time
    # and the return-time chance constraint.  It was the module constant 30.0
    # km/h, so a case whose vehicles actually move at 18.7 km/h was sized for a
    # fleet 1.6x faster than the one being evaluated.  On HCT that gave V_i = 1
    # per district, and simulating those vehicles at the real speed produced an
    # 87-minute queue.
    speed_kmh: float = VEHICLE_SPEED_KMH,
    # Chance-constraint parameters for the model's fleet rule.  Same defaults as
    # evaluate_design, so the two evaluators size a fleet identically for the
    # same design instead of one using the chance constraints and the other a
    # utilisation proxy.
    chance_eps: float = 0.05,
    vehicle_capacity: float = 12.0,
    # Simulate vehicle availability instead of assuming a vehicle is always free
    # at the window boundary.  Off by default so existing callers are unchanged;
    # the sweep turns it on so every service is judged on the same standard.
    queueing: bool = False,
    horizon_h: float = 6.0,
    # Fixed by the regime, not the method, so services compared at the same
    # (Lambda, horizon) see identical demand draws without threading scenarios
    # through each baseline's own custom_simulate signature.
    crn_seed: int = 20260830,
) -> EvaluationResult:
    """
    Continuous-space Monte Carlo evaluation.

    For each scenario:
      1. Sample n_i ~ Poisson(Lambda * T_i * p_i) demand per district.
      2. Sample demand-point locations from the continuous density f(x)
         within each district (grid-cell sampling + uniform jitter).
      3. Compute NN-TSP tour through the realised points.
      4. Derive per-district costs from the actual tour length.

    All spatial computations use km (positions converted from metres).
    """
    if design.assignment is None:
        raise ValueError("simulate_design requires a partition-based ServiceDesign with assignment.")

    block_ids = geodata.short_geoid_list
    N = len(block_ids)
    assignment = design.assignment

    # --- Positions in km ---
    block_pos_m = np.array([_get_pos(geodata, b) for b in block_ids])
    block_pos = block_pos_m / 1000.0
    depot_idx = block_ids.index(design.depot_id)
    depot_pos = block_pos[depot_idx]

    # --- Identify districts from assignment matrix ---
    roots = []  # root block indices
    for i in range(N):
        if round(assignment[i, i]) == 1:
            roots.append(i)
    n_districts = len(roots)

    block_district = np.full(N, -1, dtype=int)
    for d, root_idx in enumerate(roots):
        for j in range(N):
            if round(assignment[j, root_idx]) == 1:
                block_district[j] = d

    # --- Fine grid in km for continuous density ---
    areas_km2 = np.array([max(float(geodata.get_area(b)), 1e-12)
                           for b in block_ids])
    probs = np.array([prob_dict.get(b, 0.0) for b in block_ids])

    span = block_pos.max(axis=0) - block_pos.min(axis=0)
    pad = float(span.max()) * 0.05 + 0.05
    lo = block_pos.min(axis=0) - pad
    hi = block_pos.max(axis=0) + pad

    xs = np.linspace(lo[0], hi[0], resolution)
    ys = np.linspace(lo[1], hi[1], resolution)
    dA = float((xs[1] - xs[0]) * (ys[1] - ys[0]))  # km²
    cell_dx = float(xs[1] - xs[0]) if len(xs) > 1 else 0.0
    cell_dy = float(ys[1] - ys[0]) if len(ys) > 1 else 0.0

    xx, yy = np.meshgrid(xs, ys)
    grid_pos = np.column_stack([xx.ravel(), yy.ravel()])  # (M, 2) km

    # Nearest-block interpolation for density
    dists_gb = np.linalg.norm(
        grid_pos[:, None, :] - block_pos[None, :, :], axis=2,
    )  # (M, N)
    nearest_block = np.argmin(dists_gb, axis=1)  # (M,)

    f_vals = probs[nearest_block] / areas_km2[nearest_block]  # per km²
    f_dA = np.maximum(f_vals, 0.0) * dA               # probability mass

    # Grid cell → district (via nearest block's assignment)
    grid_district = block_district[nearest_block]

    # --- Per-district measures and sampling distributions ---
    p_dist = np.zeros(n_districts)
    # This evaluator computes no K_i.  Its tour is the NN route
    # depot -> points -> depot, so the linehaul legs are already inside tour_km
    # and charging a separate K_i would double-count them.  A round-trip K_dist
    # used to be computed here from the grid cells and then never read, which
    # also meant it silently disagreed with evaluate_design's block-based K_i.
    # evaluate_design DOES need one, because its tour is the BHH closed form,
    # which excludes the depot.
    F_dist = np.zeros(n_districts)
    T_dist = np.zeros(n_districts)

    # Per-district: cell indices, positions, sampling probabilities
    district_cells = []       # list of (cell_indices, cell_positions, cell_probs)

    for d in range(n_districts):
        root_id = block_ids[roots[d]]
        T_dist[d] = design.dispatch_intervals.get(root_id, 1.0)

        cell_mask = grid_district == d
        cell_idx = np.where(cell_mask)[0]
        mass = f_dA[cell_idx]
        total_mass = float(mass.sum())
        p_dist[d] = total_mass

        if len(cell_idx) > 0 and total_mass > 1e-15:
            cell_prob = mass / total_mass
        else:
            cell_prob = np.ones(max(len(cell_idx), 1)) / max(len(cell_idx), 1)
        district_cells.append((cell_idx, grid_pos[cell_idx], cell_prob))

        # F_i: ODD cost (inherently discrete — max over blocks)
        assigned_blocks = [block_ids[j] for j in range(N)
                           if block_district[j] == d]
        if Omega_dict and J_function and assigned_blocks:
            ref = next(iter(Omega_dict.values()))
            omega_max = np.zeros_like(ref)
            for b in assigned_blocks:
                omega_max = np.maximum(
                    omega_max, Omega_dict.get(b, np.zeros_like(ref)))
            F_dist[d] = J_function(omega_max)

    # --- Monte Carlo: sample demand points, compute NN-TSP tours ---
    # When `demand_scenarios` is supplied, every service mode is scored against
    # the SAME realised riders (common random numbers), so a difference between
    # two modes reflects their service logic rather than sampling noise.  Each
    # district takes the window [0, T_d) of the shared realisation, because
    # dispatch intervals differ by district and by mode.
    # Per-user ride distances, pooled across scenarios.  A user's in-vehicle
    # time is the distance from the depot to THEIR drop-off point along the
    # realised tour, which _nn_tsp_route already returns as `cumulative`.  The
    # previous code called _nn_tsp_length, discarded that, and approximated
    # every user by half the tour.  That made a batched user appear to ride
    # LESS than a door-to-door user to the same destination, which is
    # impossible, and it made the ride length independent of demand when in
    # fact a fuller tour means a longer ride for everyone on it.
    #
    # Every other evaluator in this package already measures per user:
    # carlsson uses cumulative_km, fully_od the direct distance, vcc the
    # per-request service time, temporal_only and fr_detour per-user arrivals.
    ride_km_all: List[float] = []

    if demand_scenarios is not None:
        n_scenarios = len(demand_scenarios)
        tour_km_scenarios = np.zeros((n_scenarios, n_districts))
        blk_to_dist = block_district  # block index -> district index (-1 = none)
        for s_i in range(n_scenarios):
            for d in range(n_districts):
                root_id = block_ids[roots[d]]
                if tour_km_overrides and root_id in tour_km_overrides:
                    tour_km_scenarios[s_i, d] = tour_km_overrides[root_id]
                    continue
                pts, blk = demand_scenarios.window(s_i, 0.0, float(T_dist[d]))
                if len(pts) == 0:
                    continue
                sel = pts[blk_to_dist[blk] == d]
                if len(sel) == 0:
                    continue
                _order, _cum, _total = _nn_tsp_route(depot_pos, sel)
                tour_km_scenarios[s_i, d] = _total
                ride_km_all.extend(_cum.tolist())
    else:
        rng = np.random.default_rng(42)
        mu = Lambda * T_dist * p_dist  # expected demand per district (D,)

        n_demand = rng.poisson(
            lam=np.broadcast_to(mu, (n_scenarios, n_districts)).copy(),
        )  # (S, D)

        tour_km_scenarios = np.zeros((n_scenarios, n_districts))

        for d in range(n_districts):
            root_id = block_ids[roots[d]]
            # Skip Monte Carlo if tour is overridden (e.g. fixed-route designs)
            if tour_km_overrides and root_id in tour_km_overrides:
                tour_km_scenarios[:, d] = tour_km_overrides[root_id]
                continue

            cell_idx, cell_pos, cell_prob = district_cells[d]
            if len(cell_idx) == 0:
                continue

            for s in range(n_scenarios):
                n_d = int(n_demand[s, d])
                if n_d == 0:
                    continue
                # Sample demand-point locations from the district density
                sampled = rng.choice(len(cell_idx), size=n_d, p=cell_prob)
                points = cell_pos[sampled].copy()
                # Uniform jitter within cell for continuous sampling
                points[:, 0] += rng.uniform(-0.5 * cell_dx, 0.5 * cell_dx, size=n_d)
                points[:, 1] += rng.uniform(-0.5 * cell_dy, 0.5 * cell_dy, size=n_d)
                # NN-TSP tour through realised demand points; keep the per-user
                # cumulative distances rather than only the tour total.
                _order, _cum, _total = _nn_tsp_route(depot_pos, points)
                tour_km_scenarios[s, d] = _total
                ride_km_all.extend(_cum.tolist())

    avg_tour_km = tour_km_scenarios.mean(axis=0)  # (D,)

    # Per-scenario replicates of the stochastic cost component.  Only the tour
    # length varies across scenarios; linehaul / ODD / T are design constants.
    _in_district_per_scen = (
        tour_km_scenarios / (discount * T_dist)[None, :]
    ).sum(axis=1)
    _in_district_est = summarize(_in_district_per_scen)

    # --- Aggregate costs ---
    # PROVIDER quantities are TOTALS across the region: what the whole fleet
    # supplies per hour.  They are NOT demand-weighted.  Weighting them by
    # p_dist made this evaluator report a per-unit-demand figure while
    # fully_od, vcc, carlsson and fr_detour all report totals, so the joint
    # methods' provider cost was understated by roughly the district count
    # relative to every mode they were compared against.  acc_fleet below was
    # already a plain sum, so the file was internally inconsistent as well.
    #
    # USER quantities stay demand-weighted and are divided by total_prob, since
    # they are averages over users rather than totals over the region.
    total_prob = max(float(p_dist.sum()), 1e-12)

    # TOUR CONVENTION FOR simulate_design: tour_km comes from _nn_tsp_length,
    # which routes depot -> points -> depot, so the depot legs are ALREADY inside
    # tour_km.  Charging K_dist separately would double-count them.  Linehaul is
    # therefore zero here, matching carlsson.py, which uses the same NN tour.
    #
    # evaluate_design below uses the OPPOSITE convention: its tour is the BHH
    # closed form beta*sqrt(Lambda*T)*alpha, which excludes the depot, so it
    # charges K_i separately.  Both are self-consistent; they must not be mixed.
    acc_linehaul    = 0.0
    acc_in_district = float((avg_tour_km / (discount * T_dist)).sum())
    acc_odd         = float((F_dist / T_dist).sum())
    acc_fleet       = float((avg_tour_km / (speed_kmh * T_dist)).sum())
    # Effective fleet from the model's rule (Proposition thm:fleet_lb), matching
    # evaluate_design and carlsson.  This used to call _effective_fleet_size
    # without the demand moments, so it fell through to the utilisation proxy
    # ceil(tour/(speed*T)) -- and since the joint methods reach their numbers
    # through THIS evaluator, they were being sized by the proxy while
    # evaluate_design used the chance constraints on the same design.
    _mom = {m.root: m for m in district_moments(design, geodata, prob_dict)}
    fleet_by_district = [0] * n_districts
    for d in range(n_districts):
        m = _mom.get(block_ids[roots[d]])
        if m is None or T_dist[d] <= 0:
            continue
        V_i, _T_i, _info = optimal_fleet_from_moments(
            C_star=float(T_dist[d]), K_i=m.K_i, mass=m.mass,
            sqrt_integral=m.alpha, Lambda=float(Lambda), beta=beta,
            speed=float(speed_kmh), eps=float(chance_eps),
            Q=float(vehicle_capacity),
        )
        fleet_by_district[d] = max(int(V_i), 1)
    raw_fleet_size = int(sum(fleet_by_district))
    # ------------------------------------------------------------------
    # User time: simulated with vehicle availability, or the closed form.
    #
    # The closed form below is T_i/2, which is the wait a user faces when a
    # vehicle is ALWAYS free at the window boundary.  This evaluator samples one
    # cycle per scenario, so it has no time axis and cannot express a vehicle
    # that has not returned -- T_i/2 is the only thing it can say, not a
    # shortcut.  Every service therefore looked as though it dispatched on
    # schedule for free, which flatters whichever design under-provisions most.
    #
    # With queueing=True the user side comes from lib.sim_metrics.simulate_batched,
    # which runs consecutive windows over a horizon and holds a dispatch until one
    # of the district's V_i vehicles is back.  The scenarios are drawn from a seed
    # fixed by the REGIME (Lambda, horizon, count) and nothing method-specific, so
    # every service compared at the same regime sees identical demand without the
    # caller having to thread scenarios through each baseline's own signature.
    # ------------------------------------------------------------------
    queue_user = None
    if queueing:
        from lib.crn import sample_demand_scenarios
        from lib.sim_metrics import simulate_batched, district_tour_hours
        from lib.fleet_sizing import fleet_from_tour_sample
        _scen = demand_scenarios if demand_scenarios is not None else \
            sample_demand_scenarios(geodata, prob_dict, Lambda=float(Lambda),
                                    horizon_h=float(horizon_h),
                                    n_scenarios=int(n_scenarios),
                                    seed=int(crn_seed))
        # ------------------------------------------------------------------
        # Re-size the fleet from the tours this simulation will actually run.
        #
        # fleet_by_district above comes from optimal_fleet_from_moments, which
        # is the model's rule and belongs to the DESIGN layer: it certifies the
        # return time using the BHH closed form.  AGENTS.md draws the line here
        # -- "the evaluation/simulation layer must not inherit them" -- and
        # sizing the evaluated fleet with BHH inherits it.  It is not a small
        # inheritance: the closed form randomises over the number of demands
        # but takes the tour given that number as its mean-field value, which
        # at n of order ten is biased low by BHH's finite-n boundary effect and
        # the nearest-neighbour gap together.  Measured, the certified round
        # trip ran 1.66x to 2.78x short of the realised 95th percentile, and
        # two districts with identical demand mass drew different fleets, one
        # of them at rho = 1.31 with a 62-minute queue behind a 9-minute
        # headway.  Whichever design happened to contain the worst-predicted
        # district then lost the comparison to BHH's bias rather than to its
        # own merits.
        #
        # The constraint is unchanged -- smallest V with the vehicle back
        # within C*V on 1-eps of dispatches.  Only the tour length stops being
        # an approximation.  Proposition thm:fleet_lb still stands as the rule
        # the model DESIGNS by; model_fleet_by_district keeps what it asked for
        # so the two can be reported against each other.
        # ------------------------------------------------------------------
        model_fleet_by_district = list(fleet_by_district)
        model_raw_fleet = int(sum(model_fleet_by_district))
        _tours = district_tour_hours(
            _scen, depot_pos, block_district, [float(t) for t in T_dist],
            float(speed_kmh), n_districts,
        )
        for _d in range(n_districts):
            if T_dist[_d] <= 0:
                continue
            _V, _ = fleet_from_tour_sample(_tours[_d], float(T_dist[_d]),
                                           eps=float(chance_eps))
            fleet_by_district[_d] = int(_V)
        raw_fleet_size = int(sum(fleet_by_district))
        _u, _p = simulate_batched(
            _scen, depot_pos, block_district, [float(t) for t in T_dist],
            float(speed_kmh), n_districts,
            fleet_by_district=fleet_by_district,
        )
        if len(_u) > 0:
            # Wait, ride and provider distance all come from THIS simulation.
            # Taking only some of them from it and the rest from the block
            # sampling above mixes two different demand draws: the ride would be
            # measured on tours the queue never ran, and the provider rate on a
            # horizon the users never saw.
            queue_user = _u
            acc_wait = float(np.mean(_u.wait_h)) * float(p_dist.sum())
            acc_in_district = float(_p.rate_kmph().mean) / max(discount, 1e-12)
        else:
            acc_wait = float((T_dist / 2.0 * p_dist).sum())
    else:
        acc_wait        = float((T_dist / 2.0 * p_dist).sum())
    # In-vehicle time is the half-tour PLUS the outbound depot leg, because a
    # user is aboard the vehicle for the linehaul as well.  K_dist is
    # round-trip, so the outbound leg is K_dist/2.
    # Half of the depot-inclusive tour already covers the outbound depot leg;
    # adding K_dist/2 would double-count it under this convention.
    # Measured per user from the realised tours.  Falls back to the half-tour
    # approximation only when no tour was simulated (e.g. every district's tour
    # was supplied through tour_km_overrides).
    if queue_user is not None and len(queue_user) > 0:
        # Same simulation as the wait and the provider rate above.
        acc_invehicle = float(np.mean(queue_user.invehicle_h)) * float(p_dist.sum())
    elif ride_km_all:
        _mean_ride_km = float(np.mean(ride_km_all))
        acc_invehicle = (_mean_ride_km / speed_kmh) * float(p_dist.sum())
    else:
        acc_invehicle = float((avg_tour_km / (2.0 * speed_kmh) * p_dist).sum())
    acc_T_w         = float((T_dist * p_dist).sum())

    avg_wait      = acc_wait / total_prob
    avg_invehicle = acc_invehicle / total_prob
    avg_walk      = walk_time_override
    total_user_time = avg_wait + avg_invehicle + avg_walk

    linehaul_cost     = acc_linehaul
    in_district_cost  = acc_in_district
    total_travel_cost = linehaul_cost + in_district_cost
    odd_cost          = acc_odd
    fleet_size        = acc_fleet
    avg_dispatch_interval = acc_T_w / total_prob

    provider_cost = (
        linehaul_cost
        + in_district_cost
        + odd_cost
        + fleet_cost_rate * raw_fleet_size
    )
    user_cost     = wr * total_user_time * total_prob
    total_cost    = provider_cost + user_cost

    return EvaluationResult(
        name=design.name,
        avg_wait_time=avg_wait,
        avg_invehicle_time=avg_invehicle,
        avg_walk_time=avg_walk,
        total_user_time=total_user_time,
        linehaul_cost=linehaul_cost,
        in_district_cost=in_district_cost,
        total_travel_cost=total_travel_cost,
        fleet_size=fleet_size,
        raw_fleet_size=raw_fleet_size,
        in_district_cost_se=_in_district_est.se,
        n_scenarios=_in_district_est.n,
        avg_dispatch_interval=avg_dispatch_interval,
        odd_cost=odd_cost,
        provider_cost=provider_cost,
        user_cost=user_cost,
        total_cost=total_cost,
        model_raw_fleet_size=(model_raw_fleet if queueing else None),
    )


def evaluate_design(
    design: ServiceDesign,
    geodata,
    prob_dict: Dict[str, float],
    Omega_dict: Dict[str, np.ndarray],
    J_function: Callable[[np.ndarray], float],
    Lambda: float,
    wr: float,
    wv: float,
    fleet_cost_rate: float = DEFAULT_FLEET_COST_RATE,
    beta: float = BETA,
    road_network=None,
    discount: float = TSP_TRAVEL_DISCOUNT,
    walk_time_override: float = 0.0,
    tour_km_overrides: Optional[Dict[str, float]] = None,
    # Chance-constraint parameters for the model's fleet rule. Defaults match
    # real_case/experiment.py so the two pipelines size fleets identically.
    chance_eps: float = 0.05,
    vehicle_capacity: float = 12.0,
    # Vehicle speed used for every time conversion here: fleet sizing, ride time
    # and the return-time chance constraint.  It was the module constant 30.0
    # km/h, so a case whose vehicles actually move at 18.7 km/h was sized for a
    # fleet 1.6x faster than the one being evaluated.  On HCT that gave V_i = 1
    # per district, and simulating those vehicles at the real speed produced an
    # 87-minute queue.
    speed_kmh: float = VEHICLE_SPEED_KMH,
) -> EvaluationResult:
    """
    Standard per-district cost evaluation.

    Per district i (root r_i, blocks B_i, dispatch interval T_i):
      K_i  = 2 * dist(depot → closest block in B_i)       [round-trip linehaul, km]
      F_i  = J(max ODD vector over B_i)                   [ODD cost]
      tour_i = BHH β√(Λ T_i) α_i  OR  road TSP on B_i    [in-district, km]
      fleet_i = tour_i / (speed × T_i)                    [amortized vehicles]
      raw_fleet_i = ceil(fleet_i)                         [effective fleet]

    User costs (per rider, averaged over demand):
      wait      = T_i / 2
      in-vehicle ≈ tour_i / (2 × speed)                   [half-tour approximation]
      walk      = walk_time_override (0 for all non-FR modes)

    Parameters
    ----------
    walk_time_override : float
        Pre-computed average walk time (hours) for FR mode; 0 elsewhere.
    """
    from lib.tsp_solver import tsp_tour_length

    if design.assignment is None:
        raise ValueError("evaluate_design requires a partition-based ServiceDesign with assignment.")

    block_ids = geodata.short_geoid_list
    N = len(block_ids)
    assignment = design.assignment
    depot_id = design.depot_id

    # Build CRS transformer once for road-network mode
    transformer = None
    if road_network is not None:
        from pyproj import Transformer
        transformer = Transformer.from_crs("EPSG:2163", "EPSG:4326", always_xy=False)

    # Accumulators (all demand-weighted)
    acc_linehaul = 0.0
    acc_in_district = 0.0
    acc_odd = 0.0
    acc_wait = 0.0          # hours × prob
    acc_invehicle = 0.0     # hours × prob
    acc_fleet = 0.0         # amortized vehicles
    acc_raw_fleet = 0       # effective fleet count
    acc_T_weighted = 0.0    # T_i × prob  (for demand-weighted mean T)
    acc_prob = 0.0

    for i, root in enumerate(block_ids):
        if round(assignment[i, i]) != 1:
            continue

        assigned = [j for j in range(N) if round(assignment[j, i]) == 1]
        if not assigned:
            continue
        assigned_blocks = [block_ids[j] for j in assigned]

        # K_i: linehaul (km to closest block in district)
        # Round-trip, per the model's definition of K_i.  See simulate_design.
        K_i = round_trip_linehaul(geodata, depot_id, assigned_blocks)

        # F_i: ODD cost
        if Omega_dict and J_function:
            ref = next(iter(Omega_dict.values()))
            district_omega = np.zeros_like(ref)
            for b in assigned_blocks:
                district_omega = np.maximum(district_omega, Omega_dict.get(b, np.zeros_like(ref)))
            F_i = J_function(district_omega)
        else:
            F_i = 0.0

        T_i = design.dispatch_intervals.get(root, 1.0)
        district_prob = sum(prob_dict.get(block_ids[j], 0.0) for j in assigned)
        alpha_i = _bhh_alpha(geodata, assigned_blocks, prob_dict)

        # In-district tour length (km)
        if tour_km_overrides and root in tour_km_overrides:
            tour_km = tour_km_overrides[root]
        elif road_network is None:
            tour_km = beta * math.sqrt(Lambda * T_i) * alpha_i
        else:
            latlon_list = []
            for b in assigned_blocks:
                x, y = _get_pos(geodata, b)
                lat, lon = transformer.transform(x, y)
                latlon_list.append((lat, lon))
            if len(latlon_list) >= 2:
                D = road_network.get_dist_matrix_km(latlon_list)
                tour_km = tsp_tour_length(D)
            else:
                tour_km = 0.0

        provider_in_district = tour_km / discount  # vehicle-km accounting for autonomy discount

        # Amortised period costs
        period_linehaul    = K_i / T_i
        period_in_district = provider_in_district / T_i
        period_odd         = F_i / T_i

        # Fleet for this district: amortized utilization and effective count.
        fleet_i = tour_km / (speed_kmh * T_i)
        # Fleet from the model's own rule (Proposition thm:fleet_lb): the
        # smallest V_i satisfying the capacity and return-time chance
        # constraints. The utilisation proxy ceil(tour/(speed*T)) is not that
        # rule and disagrees materially (3 vs 5 vehicles on the HCT case).
        # All the moments the rule needs are already in scope here.
        raw_fleet_i = _effective_fleet_size(
            tour_km, T_i, speed_kmh=speed_kmh,
            K_i=K_i, mass=district_prob, sqrt_integral=alpha_i,
            Lambda=Lambda, beta=beta,
            chance_eps=chance_eps, vehicle_capacity=vehicle_capacity,
        )
        design.vehicles_by_district[root] = int(raw_fleet_i)

        # User times per rider (hours)
        wait_i      = T_i / 2.0
        # Half-tour plus the outbound depot leg (K_i is round-trip, so K_i/2),
        # because a user is aboard for the linehaul too.
        invehicle_i = (tour_km / 2.0 + K_i / 2.0) / speed_kmh

        # Provider quantities are TOTALS across the region, not demand-weighted.
        # Same convention as simulate_design above and as fully_od, vcc,
        # carlsson and fr_detour. User quantities stay demand-weighted below.
        acc_linehaul    += period_linehaul
        acc_in_district += period_in_district
        acc_odd         += period_odd
        acc_wait        += wait_i             * district_prob
        acc_invehicle   += invehicle_i        * district_prob
        acc_fleet       += fleet_i
        acc_raw_fleet   += raw_fleet_i
        acc_T_weighted  += T_i               * district_prob
        acc_prob        += district_prob

    acc_prob = max(acc_prob, 1e-12)

    # Per-rider averages
    avg_wait      = acc_wait      / acc_prob
    avg_invehicle = acc_invehicle / acc_prob
    avg_walk      = walk_time_override
    total_user_time = avg_wait + avg_invehicle + avg_walk

    linehaul_cost      = acc_linehaul
    in_district_cost   = acc_in_district
    total_travel_cost  = linehaul_cost + in_district_cost
    odd_cost           = acc_odd
    fleet_size         = acc_fleet
    raw_fleet_size     = int(acc_raw_fleet)
    avg_dispatch_interval = acc_T_weighted / acc_prob

    provider_cost = (
        linehaul_cost
        + in_district_cost
        + odd_cost
        + fleet_cost_rate * raw_fleet_size
    )
    user_cost     = wr * total_user_time * acc_prob   # aggregate over demand
    total_cost    = provider_cost + user_cost

    return EvaluationResult(
        name=design.name,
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
