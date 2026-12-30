"""Track M: the manuscript's recurring-service objective on a finite menu.

    J(P, C, V) = phi(D) + ell * sum_i V_i + max_i h_i(c_i)

with the depot fixed (phi = 0) and the nominal distribution (ambiguity radius
0).  At radius 0 the CQCP of lib.algorithm has the closed-form solution
x_j = sqrt(p_j) on the district, so the route-growth coefficient is

    alpha_i = beta * sqrt(Lambda) * sum_{b in P_i} sqrt(p_b * a_b)

and h_i(c) is the g_bar of ``Partition._CQCP_benders`` evaluated at C = c:

    h_i(c) = (K_i + F_i)/c + alpha_i/sqrt(c)                  provider, per hour
             + w_r * (K_i/(2s) + alpha_i*sqrt(c)/s + c)         one user's hours

The minimum fleet v_i(c) is the smallest integer satisfying the capacity and
return-time chance constraints of Proposition thm:fleet_lb, exactly as
``lib.fleet_sizing.optimal_fleet_from_moments`` states them.  Headways outside
the capacity bound, or needing more than the fleet domain allows, are
infeasible and are FILTERED, never clipped (plan section 2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import gammainccinv

BETA = 0.7120
MENU_MIN = np.arange(1, 181, dtype=float)          # 1..180 minutes


@dataclass(frozen=True)
class Params:
    Lambda: float
    wr: float
    ell: float = 4.0            # fleet price per vehicle per hour of horizon
    Q: int = 12                 # physical capacity
    eps: float = 0.05           # chance-constraint violation level
    speed: float = 30.0         # km/h
    beta: float = BETA
    fleet_cap: int = 12         # total fleet domain
    vmax: int = 12              # per-district fleet domain
    menu_min: Tuple[float, ...] = tuple(MENU_MIN.tolist())

    @property
    def menu_h(self) -> np.ndarray:
        return np.asarray(self.menu_min, dtype=float) / 60.0

    def asdict(self) -> Dict:
        return {"Lambda": self.Lambda, "wr": self.wr, "ell": self.ell, "Q": self.Q,
                "eps": self.eps, "speed_kmh": self.speed, "beta": self.beta,
                "fleet_cap": self.fleet_cap, "vmax": self.vmax,
                "menu_min": [float(self.menu_min[0]), float(self.menu_min[-1]),
                             len(self.menu_min)]}


def lambda_bar(N, eps):
    """Vectorised lambda_bar(N, eps) = gammainccinv(N + 1, 1 - eps); 0 where N < 0."""
    N = np.asarray(N, dtype=float)
    out = np.zeros_like(N)
    ok = N >= 0
    out[ok] = gammainccinv(N[ok] + 1.0, 1.0 - eps)
    return out


@dataclass(frozen=True)
class Moments:
    mass: float
    sqrt_int: float            # sum_b sqrt(p_b a_b) = integral of sqrt(f)
    K: float                   # round-trip access distance, km
    F: float                   # ODD cost per dispatch, km-equivalents


def district_moments(inst, members) -> Moments:
    m = list(members)
    p = inst.prob[m]
    return Moments(mass=float(p.sum()),
                   sqrt_int=float(np.sqrt(p * inst.area_km2[m]).sum()),
                   K=float(2.0 * inst.depot_dist[m].min()),
                   F=float(inst.odd_cost(m)))


def h_curve(mom: Moments, P: Params, c=None) -> np.ndarray:
    c = P.menu_h if c is None else np.asarray(c, dtype=float)
    alpha = P.beta * np.sqrt(P.Lambda) * mom.sqrt_int
    provider = (mom.K + mom.F) / c + alpha / np.sqrt(c)
    user = mom.K / (2.0 * P.speed) + alpha * np.sqrt(c) / P.speed + c
    return provider + P.wr * user


def feasibility_matrix(mom: Moments, P: Params, c=None) -> np.ndarray:
    """(len(c), vmax) booleans: headway c with V vehicles meets both constraints."""
    c = P.menu_h if c is None else np.asarray(c, dtype=float)
    V = np.arange(1, P.vmax + 1, dtype=float)
    T = c[:, None] * V[None, :]
    denom = P.Lambda * mom.mass
    if denom <= 0:
        cond = mom.sqrt_int
    else:
        cond = mom.sqrt_int / np.sqrt(mom.mass)
    slack = P.speed * T - mom.K
    with np.errstate(divide="ignore", invalid="ignore"):
        qbar = np.where((slack > 0) & (cond > 0), (slack / (P.beta * cond)) ** 2, -1.0)
    if cond <= 0:
        qbar = np.where(slack > 0, np.inf, -1.0)
    ret_ok = qbar >= 0
    if denom <= 0:
        return ret_ok
    lam_ret = np.where(ret_ok, lambda_bar(np.where(np.isfinite(qbar), qbar, 1e9), P.eps), 0.0)
    lam_cap = float(lambda_bar(np.array([float(P.Q)]), P.eps)[0])
    load = denom * c[:, None]
    tol = 1e-12
    return ret_ok & (load <= lam_cap * (1 + tol)) & (load <= lam_ret * (1 + tol))


def fleet_curve(mom: Moments, P: Params, c=None) -> np.ndarray:
    """Minimum fleet per headway; np.inf where no V <= vmax is feasible.

    Feasibility is monotone in V: the return slack, hence q_bar and
    lambda_bar(q_bar), grow with V, and the seat filter does not involve V.  A
    bisection over 1..vmax therefore returns the first feasible V of
    feasibility_matrix with about log2(vmax) lambda_bar evaluations per headway
    instead of vmax, which matters on maps with hundreds of blocks.
    """
    c = P.menu_h if c is None else np.asarray(c, dtype=float)
    denom = P.Lambda * mom.mass
    if denom <= 0 or mom.sqrt_int <= 0:
        F = feasibility_matrix(mom, P, c)          # corner cases: the full scan
        any_ok = F.any(axis=1)
        first = np.argmax(F, axis=1) + 1
        return np.where(any_ok, first.astype(float), np.inf)
    cond = mom.sqrt_int / np.sqrt(mom.mass)
    lam_cap = float(lambda_bar(np.array([float(P.Q)]), P.eps)[0])
    load = denom * c
    tol = 1e-12
    cap_ok = load <= lam_cap * (1 + tol)

    def ok(V):
        slack = P.speed * c * V - mom.K
        pos = slack > 0
        qbar = np.where(pos, (np.where(pos, slack, 0.0) / (P.beta * cond)) ** 2, -1.0)
        lam_ret = np.where(pos, lambda_bar(np.where(pos, qbar, 0.0), P.eps), 0.0)
        return pos & cap_ok & (load <= lam_ret * (1 + tol))

    top = ok(np.full(c.size, float(P.vmax)))
    lo = np.ones(c.size)
    hi = np.full(c.size, float(P.vmax))
    while True:
        active = top & (lo < hi)
        if not active.any():
            break
        mid = np.floor((lo + hi) / 2.0)
        okm = ok(mid)
        hi = np.where(active & okm, mid, hi)
        lo = np.where(active & ~okm, mid + 1.0, lo)
    return np.where(top, hi, np.inf)


@dataclass
class DistrictCurves:
    members: Tuple[int, ...]
    mom: Moments
    h: np.ndarray
    v: np.ndarray


# --------------------------------------------------------------------------
# Fixed-partition schedulers on the finite menu
# --------------------------------------------------------------------------

@dataclass
class Schedule:
    feasible: bool
    J: float
    c_idx: List[int]
    V: List[int]
    h: List[float]
    policy: str
    reason: str = ""

    @property
    def fleet(self) -> int:
        return int(sum(self.V))


def _key(J, fleet, extra):
    return (round(J, 9), fleet, extra)


def schedule_common(curves: Sequence[DistrictCurves], P: Params) -> Schedule:
    H = np.vstack([dc.h for dc in curves])           # (k, M)
    Vm = np.vstack([dc.v for dc in curves])
    tot = Vm.sum(axis=0)
    ok = np.isfinite(tot) & (tot <= P.fleet_cap)
    if not ok.any():
        return Schedule(False, np.inf, [], [], [], "C", "no common headway meets "
                        "the chance constraints within the fleet domain")
    J = P.ell * tot + H.max(axis=0)
    J = np.where(ok, J, np.inf)
    # ties: smaller fleet, then shorter headway
    order = np.lexsort((np.arange(J.size), tot, np.round(J, 9)))
    m = int(order[0])
    return Schedule(True, float(J[m]), [m] * len(curves),
                    [int(v) for v in Vm[:, m]], [float(x) for x in H[:, m]], "C")


def schedule_diff(curves: Sequence[DistrictCurves], P: Params) -> Schedule:
    """Bottleneck-threshold scan; exact on the finite menu (validation note C)."""
    k = len(curves)
    per = []
    thresholds = []
    for dc in curves:
        ok = np.isfinite(dc.v)
        if not ok.any():
            return Schedule(False, np.inf, [], [], [], "D",
                            "a district has no feasible headway in the fleet domain")
        hs, vs, idx = dc.h[ok], dc.v[ok], np.nonzero(ok)[0]
        o = np.lexsort((idx, hs))
        hs, vs, idx = hs[o], vs[o], idx[o]
        pm = np.minimum.accumulate(vs)
        per.append((hs, vs, idx, pm))
        thresholds.append(hs)
    T = np.unique(np.concatenate(thresholds))
    tot = np.zeros(T.size)
    for hs, vs, idx, pm in per:
        pos = np.searchsorted(hs, T, side="right") - 1
        tot += np.where(pos >= 0, pm[np.maximum(pos, 0)], np.inf)
    ok = np.isfinite(tot) & (tot <= P.fleet_cap)
    if not ok.any():
        return Schedule(False, np.inf, [], [], [], "D", "fleet cap violated at every threshold")
    score = np.where(ok, P.ell * tot + T, np.inf)
    o = np.lexsort((T, tot, np.round(score, 9)))
    t = T[o[0]]
    c_idx, Vs, hsel = [], [], []
    for hs, vs, idx, pm in per:
        pos = np.searchsorted(hs, t, side="right") - 1
        vmin = pm[pos]
        cand = np.nonzero(vs[:pos + 1] == vmin)[0]
        j = cand[np.argmin(hs[cand])]
        c_idx.append(int(idx[j])); Vs.append(int(vs[j])); hsel.append(float(hs[j]))
    J = P.ell * sum(Vs) + max(hsel)
    return Schedule(True, float(J), c_idx, Vs, hsel, "D")


def brute_force(curves: Sequence[DistrictCurves], P: Params, policy: str) -> Schedule:
    """Independent enumeration for tests (small menus only)."""
    import itertools
    k = len(curves)
    M = curves[0].h.size
    best = None
    choices = [range(M)] * k if policy == "D" else [[m] for m in range(M)]
    it = itertools.product(*choices) if policy == "D" else ([m] * k for (m,) in choices)
    for combo in it:
        V = [curves[i].v[combo[i]] for i in range(k)]
        if not all(np.isfinite(V)) or sum(V) > P.fleet_cap:
            continue
        J = P.ell * sum(V) + max(curves[i].h[combo[i]] for i in range(k))
        if best is None or J < best[0] - 1e-12:
            best = (J, list(combo), [int(v) for v in V])
    if best is None:
        return Schedule(False, np.inf, [], [], [], policy, "infeasible")
    return Schedule(True, float(best[0]), best[1], best[2],
                    [float(curves[i].h[best[1][i]]) for i in range(k)], policy)


class MModel:
    """Caches district curves for one instance and parameter set."""

    def __init__(self, inst, P: Params):
        self.inst = inst
        self.P = P
        self._cache: Dict[Tuple[int, ...], DistrictCurves] = {}
        self.hits = 0

    def curves(self, members) -> DistrictCurves:
        key = tuple(sorted(int(m) for m in members))
        dc = self._cache.get(key)
        if dc is not None:
            self.hits += 1
            return dc
        mom = district_moments(self.inst, key)
        dc = DistrictCurves(key, mom, h_curve(mom, self.P), fleet_curve(mom, self.P))
        self._cache[key] = dc
        return dc

    def schedule(self, districts: Sequence[Sequence[int]], policy: str) -> Schedule:
        cv = [self.curves(d) for d in districts]
        if policy == "C":
            return schedule_common(cv, self.P)
        if policy == "D":
            return schedule_diff(cv, self.P)
        raise ValueError(f"Track M has no policy {policy!r}")
