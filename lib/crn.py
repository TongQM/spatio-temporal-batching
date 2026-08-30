"""Common random numbers, Monte Carlo error reporting, and simulation invariants.

WHY THIS EXISTS
---------------
Each service mode keeps its own simulator, because the modes differ
structurally: fixed-route riders walk to a stop and ride a loop, on-demand
riders are collected door-to-door, VCC uses virtual checkpoints, and batching
uses territories plus dispatch intervals.  A single shared simulator would
either be a union of special cases or would flatten the very distinctions the
comparison is about.

But independent simulators drawing independent demand means a difference
between two modes mixes a real effect with sampling noise.  The fix is not a
shared simulator -- it is a shared DEMAND REALISATION.  Every mode sees the
same sampled riders and serves them under its own logic.

The draw is deliberately PARTITION-INDEPENDENT: a pool of demand points over
the whole region, not per-district counts.  Per-district counts cannot be
shared, because districts differ by mode.

Usage
-----
    scen = sample_demand_scenarios(geodata, prob_dict, Lambda=9.0,
                                   horizon_h=1.0, n_scenarios=500, seed=42)
    for s in scen.scenarios:          # each is (n_s, 2) km positions
        ...                           # mode-specific service logic

    est = summarize(per_scenario_costs)
    print(est)                        # mean +/- standard error
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_CRN_SEED = 20260823


# --------------------------------------------------------------------------
# Monte Carlo error reporting
# --------------------------------------------------------------------------

@dataclass
class Estimate:
    """A Monte Carlo estimate with its standard error."""
    mean: float
    se: float
    n: int

    @property
    def ci95(self) -> tuple:
        half = 1.959963984540054 * self.se
        return (self.mean - half, self.mean + half)

    def __str__(self) -> str:
        return f"{self.mean:.4g} +/- {self.se:.2g} (n={self.n})"

    def separated_from(self, other: "Estimate", n_se: float = 2.0) -> bool:
        """True when two INDEPENDENT estimates differ by more than n_se std errors.

        Only valid when the two estimates come from independent runs.  Under
        common random numbers they are positively correlated by construction, so
        this overstates SE(difference) and throws away the variance reduction CRN
        exists to provide.  For CRN-paired estimates use paired_difference().
        """
        if not (math.isfinite(self.mean) and math.isfinite(other.mean)):
            raise ValueError(
                "cannot compare estimates with non-finite means; "
                f"got {self.mean} and {other.mean} (n={self.n}, {other.n})")
        pooled = math.sqrt(self.se ** 2 + other.se ** 2)
        if pooled <= 0:
            return self.mean != other.mean
        return abs(self.mean - other.mean) > n_se * pooled


def paired_difference(a: Sequence[float], b: Sequence[float]) -> Estimate:
    """Estimate of (mean of a) - (mean of b) from PAIRED per-scenario values.

    This is the statistic to use when two service modes were evaluated against
    the same demand realisations.  Differencing scenario by scenario cancels the
    shared demand variation, which is the entire point of common random numbers:
    the paired standard error is typically far smaller than the independent
    pooled one, so real differences become detectable with fewer scenarios.

    Requires equal length and matching scenario order.
    """
    x = np.asarray(list(a), dtype=float)
    y = np.asarray(list(b), dtype=float)
    if x.shape != y.shape:
        raise ValueError(
            f"paired_difference needs matching scenario counts, got {x.shape} and {y.shape}. "
            f"Both modes must be evaluated against the same DemandScenarios.")
    d = x - y
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("no finite paired differences")
    return summarize(d)


def summarize(values: Sequence[float]) -> Estimate:
    """Mean and standard error of the mean over scenario replicates."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return Estimate(float("nan"), float("nan"), 0)
    if n == 1:
        return Estimate(float(arr[0]), 0.0, 1)
    return Estimate(float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(n)), int(n))


# --------------------------------------------------------------------------
# Shared demand realisations
# --------------------------------------------------------------------------

@dataclass
class DemandScenarios:
    """Demand realisations shared across service modes.

    scenarios[s] is an (n_s, 2) array of demand positions in km.
    block_of[s] is an (n_s,) array of block indices each point fell in, so a
    mode that works at block granularity need not re-derive it.
    """
    scenarios: List[np.ndarray]
    block_of: List[np.ndarray]
    # arrival time in hours within [0, horizon_h), same ordering as scenarios[s]
    times: List[np.ndarray]
    Lambda: float
    horizon_h: float
    seed: int
    block_ids: List[str]

    def __len__(self) -> int:
        return len(self.scenarios)

    def window(self, s: int, t0: float, t1: float):
        """Points of scenario `s` arriving in [t0, t1).

        Lets modes with DIFFERENT dispatch intervals consume the same
        realisation: a district batching over T takes window(s, 0, T), a
        fully on-demand mode takes the whole horizon.  Without this, CRN
        cannot span modes whose time structure differs.

        Returns (positions, block_indices).
        """
        if t1 > self.horizon_h + 1e-12:
            raise ValueError(
                f"window [{t0}, {t1}) exceeds the sampled horizon {self.horizon_h}h. "
                f"Demand would be silently undercounted by ~{t1 / self.horizon_h:.1f}x. "
                f"Re-sample with horizon_h >= the largest dispatch interval.")
        t = self.times[s]
        m = (t >= t0) & (t < t1)
        return self.scenarios[s][m], self.block_of[s][m]

    @property
    def counts(self) -> np.ndarray:
        return np.array([len(s) for s in self.scenarios], dtype=int)



def _block_point_pools(geodata, ids, seed: int, pool_size: int = 512):
    """Points drawn uniformly inside each block, for jittering demand.

    Users live somewhere inside their block, not at its centroid, so a sampled
    demand has to be placed within the block's footprint.  The previous version
    drew uniformly in a disc of the block's AREA centred on the centroid: for a
    square block of side s that disc has radius s/sqrt(pi) = 0.564 s against a
    half-side of 0.5 s, so it spills past every edge and can place a user in a
    neighbouring district.  That inflates tour lengths, and it inflates them by
    different amounts for different partitions, so it moves designs against each
    other rather than shifting everything equally.

    When the geodata carries real polygons (GeoData holds a GeoDataFrame in
    EPSG:2163 metres, indexed by short GEOID) the points are rejection-sampled
    inside the actual footprint.  Otherwise the fallback is an equal-area SQUARE
    about the centroid, which is exact for the square cells of the synthetic
    grids and never spills further than the block's own extent.

    A pool is drawn once per block and sampled from thereafter, which keeps this
    O(1) per demand point instead of a shapely containment test per point.  The
    pool RNG is derived from the caller's seed, so common random numbers hold.
    """
    rng = np.random.default_rng((int(seed) ^ 0x9E3779B9) & 0xFFFFFFFF)
    gdf = getattr(geodata, "gdf", None)
    has_poly = gdf is not None and getattr(gdf, "columns", None) is not None \
        and "geometry" in gdf.columns

    pools = []
    for b in ids:
        centre = _pos_km(geodata, b)
        area = max(float(geodata.get_area(b)), 1e-12)
        drawn = None
        if has_poly:
            try:
                from shapely.geometry import Point
                geom = gdf.geometry[b]
                minx, miny, maxx, maxy = geom.bounds
                keep = []
                # bounded attempts: a degenerate or sliver polygon must not spin
                for _ in range(24):
                    n = pool_size * 3
                    xs = rng.uniform(minx, maxx, size=n)
                    ys = rng.uniform(miny, maxy, size=n)
                    for x, y in zip(xs, ys):
                        if geom.contains(Point(x, y)):
                            keep.append((x / 1000.0, y / 1000.0))
                            if len(keep) >= pool_size:
                                break
                    if len(keep) >= pool_size:
                        break
                if len(keep) >= 8:
                    drawn = np.asarray(keep, dtype=float)
            except Exception:
                drawn = None
        if drawn is None:
            # equal-area square about the centroid: exact for square cells
            half = math.sqrt(area) / 2.0
            drawn = centre + rng.uniform(-half, half, size=(pool_size, 2))
        pools.append(drawn)
    return pools


def sample_demand_scenarios(
    geodata,
    prob_dict: Dict[str, float],
    Lambda: float,
    horizon_h: float = 1.0,
    n_scenarios: int = 500,
    seed: int = DEFAULT_CRN_SEED,
    block_ids: Optional[Sequence[str]] = None,
) -> DemandScenarios:
    """Sample partition-independent demand realisations.

    Each scenario draws N ~ Poisson(Lambda * horizon_h) riders, places each in a
    block with probability prob_dict[block], and jitters uniformly inside the
    block's area (approximated as a disc of equal area, centred on the block
    centroid).

    The same `seed` reproduces the same realisations, so two service modes
    evaluated against the same DemandScenarios differ only by their service
    logic -- not by sampling noise.
    """
    if Lambda < 0:
        raise ValueError(f"Lambda must be non-negative, got {Lambda}")
    if horizon_h <= 0:
        raise ValueError(f"horizon_h must be positive, got {horizon_h}")

    ids = list(block_ids) if block_ids is not None else list(geodata.short_geoid_list)
    p = np.array([float(prob_dict.get(b, 0.0)) for b in ids], dtype=float)
    total = p.sum()
    if total <= 0:
        raise ValueError("prob_dict has no mass over the given blocks")
    p = p / total

    # Points inside each block's real footprint, or an equal-area square when
    # no polygon is available.  See _block_point_pools for why the old
    # equal-area DISC was wrong: it overflows the block by construction.
    cent = np.array([_pos_km(geodata, b) for b in ids], dtype=float)
    pools = _block_point_pools(geodata, ids, seed)

    rng = np.random.default_rng(seed)
    mu = float(Lambda) * float(horizon_h)

    scen: List[np.ndarray] = []
    blocks: List[np.ndarray] = []
    times: List[np.ndarray] = []
    for _ in range(int(n_scenarios)):
        n = int(rng.poisson(mu))
        if n == 0:
            scen.append(np.empty((0, 2)))
            blocks.append(np.empty(0, dtype=int))
            times.append(np.empty(0))
            continue
        idx = rng.choice(len(ids), size=n, p=p)
        # uniform inside the block itself
        pts = np.empty((n, 2), dtype=float)
        for k, j in enumerate(idx):
            pool = pools[j]
            pts[k] = pool[rng.integers(len(pool))]
        # Arrival times: uniform over the horizon, which is the conditional
        # distribution of Poisson arrival times given the count.  Sorted so a
        # mode can scan windows in order.
        t = np.sort(rng.uniform(0.0, horizon_h, size=n))
        scen.append(pts)
        blocks.append(idx)
        times.append(t)

    return DemandScenarios(scenarios=scen, block_of=blocks, times=times,
                           Lambda=float(Lambda), horizon_h=float(horizon_h),
                           seed=int(seed), block_ids=ids)


def _pos_km(geodata, block_id) -> np.ndarray:
    """(x, y) in km for a block.

    Mirrors lib.baselines.base._get_pos, which is the accessor the real classes
    actually satisfy: GeoData exposes `.pos`, ToyGeoData exposes
    `.block_to_coord`. An earlier version probed for get_position/get_centroid/
    get_pos, which NO class in this repository defines, so this raised on every
    real geodata and passed only against a stub in the tests.

    Deliberately no try/except: a broken accessor must surface, not be reported
    as a missing one.
    """
    if hasattr(geodata, "pos") and geodata.pos is not None:
        return np.asarray(geodata.pos[block_id], dtype=float) / 1000.0
    if hasattr(geodata, "block_to_coord") and hasattr(geodata, "short_geoid_list"):
        idx = list(geodata.short_geoid_list).index(block_id)
        row, col = geodata.block_to_coord[idx]
        return np.array([float(col), float(row)], dtype=float)
    # test stubs and any future accessor
    for attr in ("get_position", "get_centroid", "get_pos"):
        fn = getattr(geodata, attr, None)
        if callable(fn):
            return np.asarray(fn(block_id), dtype=float) / 1000.0
    raise AttributeError(
        f"geodata exposes no position accessor for block {block_id!r}; "
        f"expected .pos, .block_to_coord, or a get_position()-style method")


# --------------------------------------------------------------------------
# Simulation invariants
# --------------------------------------------------------------------------

class InvariantError(AssertionError):
    """A simulation violated a condition that makes its output meaningless."""


def check_horizon_covers_cycles(horizon_s: float, cycle_s: Sequence[float],
                                min_cycles: float = 3.0, label: str = "") -> None:
    """Fail loudly when the simulated horizon is too short to be meaningful.

    Motivated by a real defect: the HCT fixed-route simulation defaulted to
    sim_time=3600 s against route cycles of 7588 / 8657 / 11263 s, so it never
    completed one circuit.  Riders at unreached stops were never served and
    never recorded, and the reported wait was 4x too low.  The run completed
    without error and the numbers looked plausible.
    """
    worst = max(float(c) for c in cycle_s) if len(cycle_s) else 0.0
    if worst <= 0:
        return
    got = float(horizon_s) / worst
    if got < min_cycles:
        raise InvariantError(
            f"{label or 'simulation'}: horizon {horizon_s:.0f}s covers only "
            f"{got:.2f} of the longest cycle ({worst:.0f}s); need >= {min_cycles}. "
            f"Riders at unreached stops are silently dropped.")


def check_all_demand_served(n_generated: int, n_served: int,
                            tol: float = 0.02, label: str = "") -> None:
    """Fail when a material fraction of generated demand was never served."""
    if n_generated <= 0:
        return
    missed = 1.0 - (float(n_served) / float(n_generated))
    if missed > tol:
        raise InvariantError(
            f"{label or 'simulation'}: {missed:.1%} of generated demand was never "
            f"served ({n_served}/{n_generated}); metrics are averaged over a "
            f"biased subset.")


def check_throughput(n_served: int, Lambda: float, horizon_h: float,
                     rel_tol: float = 0.25, label: str = "") -> None:
    """Served count should track Lambda * horizon."""
    expected = float(Lambda) * float(horizon_h)
    if expected <= 0:
        return
    rel = abs(float(n_served) - expected) / expected
    if rel > rel_tol:
        raise InvariantError(
            f"{label or 'simulation'}: served {n_served} vs expected "
            f"{expected:.1f} (Lambda*horizon), off by {rel:.0%}.")
