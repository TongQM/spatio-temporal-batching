"""Plan v4, cost with service protection (CSP-BHH): fixed-partition machinery.

Builds on the pilot solver (``lib.campaign.protected``).  For a fixed partition,
a policy and service limits (tau_T on every district's pooled mean total time,
tau_W on every district's pooled inverted-CDF p95 wait):

    minimise  ell * sum_i V_i + sum_i nonfleet_i(c_i, V_i)

over the finite option tables, exactly, by a dynamic programme over the shared
fleet cap.  Additions for v4 (see experiment-design-v4-validation.md):

* ``solve_top`` returns the M lowest-cost distinct complete designs (plan 6.2.1),
  for any limits, from ONE set of cached tables (limits never enter a table);
* tables may drop headways that the eligibility-wait bound proves infeasible
  for every limit up to ``prune_wait_min`` (exact: a passenger never boards
  before the first slot strictly after arrival, and a slot never departs before
  its nominal time, so the wait is at least that eligibility wait);
* ``violation`` gives the local search a direction through infeasible
  partitions; feasible scores always stay below ``PENALTY``;
* ``solve_fixed_fleet`` optimises timing with the fleet frozen (plan 7.2);
* ``score_designs`` rescores many fixed designs, simulating each
  (district, option, fleet) once, for validation and design-set records;
* ``csp_metrics`` / ``csp_arrays`` read the v4 quantities off a locked-design
  evaluation (district service, exceedances, fixed blocks, tour-cycle
  exceedance, route decomposition).

Service limits are empirical sample constraints, not probability certificates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit

from lib.campaign.operational import LRU, TIE_TOL, rank_tol
from lib.campaign.partition import canonical, districts, is_connected
from lib.campaign.protected import (ProtectedModel, ProtectedStore, ServiceLimits,
                                    _validate_policy)
from lib.campaign.sim import _departures, _eligible_slot

CSP_VERSION = "csp-v4-1"
PENALTY = 1.0e7          # infeasible search scores are PENALTY + 1000 * violation
LIMIT_TOL = 1e-9         # minutes; floating-point error only, not a service slack
TAU_W_GRID = (5.0, 10.0, 15.0)


@njit(cache=True)
def _eligibility_waits(t, c):
    out = np.empty(t.size)
    for j in range(t.size):
        out[j] = _eligible_slot(t[j], c) * c - t[j]
    return out


@dataclass
class CSPTable:
    """Options of one district; limits never enter (plan 6.1)."""
    members: Tuple[int, ...]
    policy: str                 # "Q" or "R"
    c_idx: np.ndarray           # -1 for count
    V: np.ndarray
    cost_rate: np.ndarray       # nonfleet provider cost per horizon hour
    mean_total_h: np.ndarray
    p95_wait_h: np.ndarray
    n_users: int
    n_pruned: int = 0           # headways dropped by the eligibility-wait bound
    n_planning: int = 0         # headways whose planning fleet fits the domain

    def __len__(self):
        return int(self.V.size)


@dataclass
class CSPDesign:
    labels: Tuple[int, ...]
    policy: str                 # Q, C or D
    c_idx: Tuple[int, ...]      # -1 for Q
    V: Tuple[int, ...]
    cost: float                 # provider cost per hour on the model's scenarios
    district_mean_total_h: Tuple[float, ...] = ()
    district_p95_wait_h: Tuple[float, ...] = ()

    @property
    def fleet(self) -> int:
        return int(sum(self.V))

    @property
    def k(self) -> int:
        return len(self.V)


@dataclass
class Failure:
    reason: str                 # planning | service | fleet_cap | empty | common_headway
    violation: float
    detail: str = ""


def allowed(mean_h, tail_h, limits: ServiceLimits):
    return ((np.asarray(mean_h) * 60.0 <= limits.mean_total_min + LIMIT_TOL) &
            (np.asarray(tail_h) * 60.0 <= limits.p95_wait_min + LIMIT_TOL))


def canonical_design(labels, c, V):
    """Canonical identity of a design (plan 6.2.1).

    Per-district lists follow ``districts(labels)``, i.e. districts ordered by
    their smallest block, which is how the evaluator pairs them; relabelling
    the districts therefore leaves c and V in place.
    """
    lab = canonical(labels)
    if len(c) != max(lab) + 1 or len(V) != max(lab) + 1:
        raise ValueError("per-district lists must match the number of districts")
    return lab, tuple(c), tuple(int(v) for v in V)


class CSPModel(ProtectedModel):
    """Exact finite-option CSP solver for fixed partitions on one scenario set."""

    def __init__(self, inst, sset, P, batch=None, timeout_h=0.0, store=None,
                 prune_wait_min: Optional[float] = None, require_connected: bool = True):
        super().__init__(inst, sset, P, ServiceLimits(1e9, 1e9), batch=batch,
                         timeout_h=timeout_h, store=store)
        if prune_wait_min is not None and not (math.isfinite(prune_wait_min) and prune_wait_min > 0):
            raise ValueError("prune_wait_min must be positive and finite")
        self.prune_wait_min = None if prune_wait_min is None else float(prune_wait_min)
        self.require_connected = bool(require_connected)
        self.m._cache = LRU(50000)            # district BHH curves, bounded
        self.tables_built = 0
        self.menu_pos = {round(float(x), 6): i for i, x in enumerate(P.menu_min)}

    # ------------------------------------------------------------------ tables
    def _table_key(self, members, policy):
        _validate_policy(policy)
        return (tuple(sorted(int(x) for x in members)),
                "Q" if policy == "Q" else "R", self.batch, self.timeout_h,
                None if policy == "Q" else self.prune_wait_min)

    def trips(self, dd, ci):
        return (dd.count(self.batch, self.timeout_h) if ci < 0 else
                dd.recurring(float(self.P.menu_h[ci])))

    def table(self, members, policy) -> CSPTable:
        key = self._table_key(members, policy)
        cached = self._tables.get(key)
        if cached is not None:
            self.table_hits += 1
            return cached
        dd = self.data(key[0])
        rows = []
        pruned = planning = 0
        if dd.n_pax:
            if policy == "Q":
                choices = [(-1, 1)]
            else:
                vmin = self.m.curves(key[0]).v
                choices = [(ci, int(v)) for ci, v in enumerate(vmin) if np.isfinite(v)]
                planning = len(choices)
            F = self.inst.odd_cost(key[0])
            for ci, first in choices:
                if ci >= 0 and self.prune_wait_min is not None:
                    e = _eligibility_waits(dd.t, float(self.P.menu_h[ci]))
                    if float(np.quantile(e, .95, method="inverted_cdf")) * 60.0 > \
                            self.prune_wait_min + LIMIT_TOL:
                        pruned += 1
                        continue
                tr = self.trips(dd, ci)
                cost = self._rates(dd, tr, F)
                for v in range(first, self.P.vmax + 1):
                    mean, tail, no_delay = self._measure(dd, tr, v)
                    rows.append((ci, v, cost, mean, tail))
                    self.store.fixed[(key, ci, v)] = (cost, mean, tail)
                    if no_delay:
                        # Beyond this fleet no departure moves, so the larger
                        # fleets are copied, not simulated.  They are dominated
                        # on THIS sample and never win the optimum, but they are
                        # distinct complete designs: the top-5 lists keep them
                        # for validation (plan 6.2.1 and 6.2.4).
                        for v2 in range(v + 1, self.P.vmax + 1):
                            rows.append((ci, v2, cost, mean, tail))
                        break
        a = np.asarray(rows, dtype=float).reshape(-1, 5)
        tb = CSPTable(key[0], key[1], a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2],
                      a[:, 3], a[:, 4], dd.n_pax, pruned, planning)
        self._tables[key] = tb
        self.tables_built += 1
        return tb

    # --------------------------------------------------------------- structure
    def check_partition(self, labels, dists=None):
        labels = canonical(labels)
        ds = districts(labels)
        if dists is not None and [tuple(sorted(d)) for d in dists] != ds:
            raise ValueError("districts must match canonical label membership and order")
        if len(labels) != self.inst.n or not ds:
            raise ValueError("labels must cover every block")
        if self.require_connected and any(not is_connected(d, self.inst.neighbors) for d in ds):
            raise ValueError("partition must have nonempty connected districts")
        return labels, ds

    # ------------------------------------------------------------------ solve
    def _options(self, tb: CSPTable, limits: ServiceLimits, M: int, common=None):
        """Per fleet size, the M cheapest service-feasible options: {V: [(value, ci, j)]}."""
        ok = allowed(tb.mean_total_h, tb.p95_wait_h, limits)
        if common is not None:
            ok &= tb.c_idx == common
        out: Dict[int, List] = {}
        for j in np.nonzero(ok)[0]:
            v = int(tb.V[j])
            out.setdefault(v, []).append((float(tb.cost_rate[j] + self.P.ell * v),
                                          int(tb.c_idx[j]), int(j)))
        for v in out:
            out[v].sort()
            del out[v][M:]
        return out

    def _dp(self, tables, opts, M):
        """Keep the M best partial designs per total fleet.  Exact: a design in the
        global top M uses, in every district, one of that district's M cheapest
        options at its own fleet (otherwise M cheaper distinct designs exist)."""
        states = {0: [(0.0, (), (), ())]}
        for row in opts:
            nxt: Dict[int, List] = {}
            for f, lst in states.items():
                for v, cands in row.items():
                    f2 = f + v
                    if f2 > self.P.fleet_cap:
                        continue
                    bucket = nxt.setdefault(f2, [])
                    for val, cs, vs, js in lst:
                        for add, ci, j in cands:
                            bucket.append((val + add, cs + (ci,), vs + (v,), js + (j,)))
            for f2 in nxt:
                nxt[f2].sort()
                del nxt[f2][M:]
            states = nxt
            if not states:
                return []
        out = [e for lst in states.values() for e in lst]
        return out

    def solve_top(self, labels, policy, limits: ServiceLimits, M: int = 1):
        """(designs, failure): up to M lowest-cost distinct designs, cheapest first."""
        _validate_policy(policy)
        labels, ds = self.check_partition(labels)
        tables = [self.table(d, policy) for d in ds]
        if any(tb.n_users == 0 for tb in tables):
            return [], Failure("empty", self.violation(tables, policy, limits),
                               "a district has no design-set passenger: insufficient evidence")
        if policy == "C":
            commons = set(tables[0].c_idx.tolist())
            for tb in tables[1:]:
                commons &= set(tb.c_idx.tolist())
            groups = sorted(commons)
        else:
            groups = [None]
        found = []
        for common in groups:
            opts = [self._options(tb, limits, M, common) for tb in tables]
            if any(not o for o in opts):
                continue
            found += self._dp(tables, opts, M)
        if not found:
            return [], Failure(self._why(tables, policy, limits),
                               self.violation(tables, policy, limits))
        ranked = rank_tol(found, lambda e: e[0], lambda e: (sum(e[2]), e[1], e[2]), limit=M)
        out = []
        for val, cs, vs, js in ranked:
            out.append(CSPDesign(labels, policy, tuple(cs), tuple(vs), float(val),
                                 tuple(float(tb.mean_total_h[j]) for tb, j in zip(tables, js)),
                                 tuple(float(tb.p95_wait_h[j]) for tb, j in zip(tables, js))))
        return out, None

    def _why(self, tables, policy, limits):
        empty = [tb for tb in tables if len(tb) == 0]
        if empty:
            # a table emptied by the eligibility-wait bound rejects on the wait
            # limit, not on the planning filters (plans 5.3 and 7.2 keep them apart)
            return ("service (eligibility-wait bound)" if all(tb.n_planning > 0 for tb in empty)
                    else "planning")
        feas = [allowed(tb.mean_total_h, tb.p95_wait_h, limits) for tb in tables]
        if any(not f.any() for f in feas):
            return "service"
        if policy == "C":
            common = set.intersection(*[set(tb.c_idx[f].tolist()) for tb, f in zip(tables, feas)])
            if not common:
                return "common_headway"
        return "fleet_cap"

    def violation(self, tables, policy, limits: ServiceLimits) -> float:
        """Relative excess over the limits of the least-violating options, plus the
        relative fleet excess when every district could meet the limits."""
        per_c = None
        tot = 0.0
        viols = []
        for tb in tables:
            if tb.n_users == 0 or len(tb) == 0:
                viols.append(None)
                continue
            m = np.maximum(tb.mean_total_h * 60.0 / limits.mean_total_min - 1.0, 0.0)
            w = np.maximum(tb.p95_wait_h * 60.0 / limits.p95_wait_min - 1.0, 0.0)
            viols.append(m + w)
        if policy == "C":
            commons = None
            for tb, v in zip(tables, viols):
                if v is None:
                    continue
                s = set(tb.c_idx.tolist())
                commons = s if commons is None else commons & s
            best = None
            for c in sorted(commons or ()):
                s, fl = 0.0, 0
                for tb, v in zip(tables, viols):
                    if v is None:
                        s += 10.0
                        continue
                    sel = tb.c_idx == c
                    s += float(v[sel].min())
                    z = sel & (v <= 0)
                    fl += int(tb.V[z].min()) if z.any() else 0
                if s <= 0:
                    s = max(fl - self.P.fleet_cap, 0) / self.P.fleet_cap
                best = s if best is None else min(best, s)
            return float(10.0 * len(tables) if best is None else best)
        fl = 0
        for tb, v in zip(tables, viols):
            if v is None:
                tot += 10.0
                continue
            tot += float(v.min())
            z = v <= 0
            fl += int(tb.V[z].min()) if z.any() else 0
        if tot <= 0:
            tot = max(fl - self.P.fleet_cap, 0) / self.P.fleet_cap
        return float(tot)

    def search_score(self, labels, policy, limits, extra_limits=()):
        """Score for the local search, plus the best design under each limit set."""
        designs, fail = self.solve_top(labels, policy, limits, 1)
        if designs:
            score = designs[0].cost
        else:
            score = PENALTY + 1000.0 * max(fail.violation, 0.0)
        others = []
        for lim in extra_limits:
            d, _ = self.solve_top(labels, policy, lim, 1)
            others.append(d[0] if d else None)
        return score, (designs[0] if designs else None, others, fail)

    # ------------------------------------------------------------ fixed fleet
    def _row_at(self, tb: CSPTable, ci: int, v: int):
        rows = np.nonzero(tb.c_idx == ci)[0]
        if rows.size == 0:
            return None
        Vs = tb.V[rows]
        if v < Vs.min():
            return None                      # below the planning fleet
        hit = rows[Vs == v]
        if hit.size:
            return int(hit[0])
        return int(rows[np.argmax(Vs)]) if v > Vs.max() else None

    def solve_fixed_fleet(self, labels, policy, V, limits: ServiceLimits):
        """Cheapest timing with the district fleets frozen; (design, failure)."""
        labels, ds = self.check_partition(labels)
        V = tuple(int(v) for v in V)
        if len(V) != len(ds):
            raise ValueError("one fleet per district")
        tables = [self.table(d, policy) for d in ds]
        if any(tb.n_users == 0 for tb in tables):
            return None, Failure("empty", np.inf)
        if sum(V) > self.P.fleet_cap or any(v < 1 or v > self.P.vmax for v in V):
            return None, Failure("fleet_cap", np.inf)
        def pick(tb, v, ci):
            j = self._row_at(tb, ci, v)
            if j is None:
                return None
            ok = allowed(tb.mean_total_h[j], tb.p95_wait_h[j], limits)
            return (float(tb.cost_rate[j]), j) if ok else ("service", j)
        if policy == "Q":
            chosen = []
            for tb, v in zip(tables, V):
                r = pick(tb, v, -1)
                if r is None or r[0] == "service":
                    return None, Failure("service", np.inf)
                chosen.append((-1, r[1]))
        else:
            per = []
            planning_ok = True
            for tb, v in zip(tables, V):
                opts = {}
                any_plan = False
                for ci in sorted(set(tb.c_idx.tolist())):
                    r = pick(tb, v, ci)
                    if r is None:
                        continue
                    any_plan = True
                    if r[0] != "service":
                        opts[ci] = r
                planning_ok &= any_plan or tb.n_pruned > 0
                per.append(opts)
            if not planning_ok:
                return None, Failure("planning", np.inf)
            if policy == "D":
                if any(not o for o in per):
                    return None, Failure("service", np.inf)
                chosen = [min(((val, ci, j) for ci, (val, j) in o.items()))[1:] for o in per]
            else:
                common = set.intersection(*[set(o) for o in per])
                if not common:
                    return None, Failure("service", np.inf)
                best = min(common, key=lambda ci: (sum(o[ci][0] for o in per), ci))
                chosen = [(best, o[best][1]) for o in per]
        cost = self.P.ell * sum(V) + sum(float(tb.cost_rate[j]) for tb, (_, j) in zip(tables, chosen))
        return CSPDesign(labels, policy, tuple(ci for ci, _ in chosen), V, float(cost),
                         tuple(float(tb.mean_total_h[j]) for tb, (_, j) in zip(tables, chosen)),
                         tuple(float(tb.p95_wait_h[j]) for tb, (_, j) in zip(tables, chosen))), None

    # ---------------------------------------------------------- fixed designs
    def domain_check(self, labels, policy, c_idx, V) -> str:
        """'' when the design is inside the physical/planning/fleet domain."""
        try:
            labels, ds = self.check_partition(labels)
        except ValueError as e:
            return f"structure: {e}"
        if len(V) != len(ds) or len(c_idx) != len(ds):
            return "structure: per-district lists do not match the partition"
        if any(int(v) != v or v < 1 or v > self.P.vmax for v in V):
            return "fleet outside 1..vmax"
        if sum(V) > self.P.fleet_cap:
            return "total fleet above the cap"
        if policy == "Q":
            return "" if all(int(ci) == -1 for ci in c_idx) else "count design with a headway"
        if any(int(ci) < 0 or int(ci) >= len(self.P.menu_min) for ci in c_idx):
            return "headway outside the menu"
        if policy == "C" and len(set(int(ci) for ci in c_idx)) > 1:
            return "common-schedule design with unequal headways"
        for d, ci, v in zip(ds, c_idx, V):
            if not v >= self.m.curves(d).v[int(ci)]:
                return "below the BHH/capacity planning fleet"
        return ""

    def score_designs(self, designs: Sequence[Tuple], progress=None) -> List[Dict]:
        """Rescore fixed designs (labels, policy, c_idx, V) without resizing.

        Each (district, option) is simulated once and each fleet scored from the
        same trips, so a large library costs little more than its distinct
        district options.  Returns per design: domain reason, provider cost,
        district passenger counts, mean totals and p95 waits (hours).
        """
        out: List[Optional[Dict]] = [None] * len(designs)
        need: Dict[Tuple, set] = {}
        plan = []
        for i, (labels, policy, c_idx, V) in enumerate(designs):
            why = self.domain_check(labels, policy, c_idx, V)
            if why:
                out[i] = {"domain": why}
                continue
            ds = districts(canonical(labels))
            parts = []
            for d, ci, v in zip(ds, c_idx, V):
                kk = (tuple(d), "Q" if policy == "Q" else "R", int(ci))
                need.setdefault(kk, set()).add(int(v))
                parts.append((kk, int(v)))
            plan.append((i, policy, V, parts))
        res: Dict[Tuple, Tuple] = {}
        for (d, kind, ci), Vs in sorted(need.items()):
            dd = self.data(d)
            if dd.n_pax == 0:
                for v in Vs:
                    res[(d, kind, ci, v)] = (np.nan, np.nan, np.nan, 0)
                continue
            tr = self.trips(dd, ci)
            cost = self._rates(dd, tr, self.inst.odd_cost(d))
            for v in sorted(Vs):
                mean, tail, _ = self._measure(dd, tr, v)
                res[(d, kind, ci, v)] = (cost, mean, tail, dd.n_pax)
        for i, policy, V, parts in plan:
            vals = [res[kk + (v,)] for kk, v in parts]
            n = [int(x[3]) for x in vals]
            out[i] = {"domain": "", "n": n,
                      "insufficient": any(x == 0 for x in n),
                      "cost": float(self.P.ell * sum(V) + sum(x[0] for x in vals))
                      if all(x == x for x in (y[0] for y in vals)) else float("nan"),
                      "mean_total_h": [float(x[1]) for x in vals],
                      "p95_wait_h": [float(x[2]) for x in vals]}
        return out


def passes(score: Dict, limits: ServiceLimits) -> bool:
    """Validation admissibility of one rescored design (plan 6.3)."""
    if score is None or score.get("domain") or score.get("insufficient", True):
        return False
    if not np.isfinite(score["cost"]):
        return False
    return bool(np.all(allowed(score["mean_total_h"], score["p95_wait_h"], limits)))


# ---------------------------------------------------------------------------
# v4 quantities of a locked-design evaluation
# ---------------------------------------------------------------------------

def csp_arrays(ev, tau_grid=TAU_W_GRID) -> Dict[str, np.ndarray]:
    """(k, S) aggregates the paired bootstrap rebuilds every v4 quantity from."""
    out = ev.scenario_arrays()
    for tau in tau_grid:
        rows = []
        for r, dd in zip(ev.runs, ev.data):
            exc = (r.p_wait * 60.0 > tau + LIMIT_TOL).astype(float)
            rows.append(np.bincount(dd.scen, weights=exc, minlength=ev.n_scen))
        out[f"exc{tau:g}"] = np.vstack(rows)
    return out


def csp_metrics(ev, tau_grid=TAU_W_GRID) -> Dict:
    """Every v4 reporting quantity of one frozen design on one scenario set."""
    base = ev.metrics()
    S, H = ev.n_scen, ev.H
    d = ev.design
    q = lambda a, x: float(np.quantile(a, x, method="inverted_cdf")) if a.size else float("nan")
    dist = []
    for i, (r, dd) in enumerate(zip(ev.runs, ev.data)):
        n = int(dd.n_pax)
        tr = r.trips
        nb = int(tr.b_scen.size)
        c = d.c_h[i]
        cycle = None if c is None else float(c) * int(d.V[i])
        exceed_cycle = (None if cycle is None or nb == 0 else
                        float(np.mean(tr.b_hours > cycle + 1e-12)))
        dist.append({
            "n": n, "V": int(d.V[i]), "headway_min": None if c is None else 60.0 * float(c),
            "mean_total_min": 60.0 * float(r.p_total.mean()) if n else None,
            "mean_wait_min": 60.0 * float(r.p_wait.mean()) if n else None,
            "mean_ride_min": 60.0 * float(tr.p_ride_h.mean()) if n else None,
            "p95_wait_min": 60.0 * q(r.p_wait, .95) if n else None,
            "p95_total_min": 60.0 * q(r.p_total, .95) if n else None,
            "exceed": {f"{t:g}": (float(np.mean(r.p_wait * 60.0 > t + LIMIT_TOL)) if n else None)
                       for t in tau_grid},
            "nonfleet_rate": float((tr.b_km.sum() + ev.F[i] * nb) / (S * H)),
            "dispatches": nb,
            "late_frac": float(np.mean(r.dep - tr.b_nom > 1e-12)) if nb else 0.0,
            "tour_cycle_exceed_frac": exceed_cycle,
            "deferred_frac": float(tr.p_deferred.mean()) if n else 0.0,
        })
    # fixed original blocks (plan 2.3): common across designs
    nb_ = ev.n_blocks
    cnt = np.zeros(nb_)
    tot = np.zeros(nb_)
    wt = np.zeros(nb_)
    waits = [[] for _ in range(nb_)]
    for r, dd in zip(ev.runs, ev.data):
        b = ev._blk[dd.idx]
        np.add.at(cnt, b, 1.0)
        np.add.at(tot, b, r.p_total)
        np.add.at(wt, b, r.p_wait)
        order = np.argsort(b, kind="stable")
        bs = b[order]
        ws = r.p_wait[order]
        cuts = np.searchsorted(bs, np.arange(nb_ + 1))
        for j in range(nb_):
            if cuts[j + 1] > cuts[j]:
                waits[j].append(ws[cuts[j]:cuts[j + 1]])
    blocks = []
    for j in range(nb_):
        w = np.concatenate(waits[j]) if waits[j] else np.zeros(0)
        blocks.append({"n": int(cnt[j]),
                       "mean_total_min": 60.0 * tot[j] / cnt[j] if cnt[j] else None,
                       "mean_wait_min": 60.0 * wt[j] / cnt[j] if cnt[j] else None,
                       "p95_wait_min": 60.0 * q(w, .95) if w.size else None,
                       "exceed": {f"{t:g}": (float(np.mean(w * 60.0 > t + LIMIT_TOL))
                                             if w.size else None) for t in tau_grid}})
    disp = sum(x["dispatches"] for x in dist)
    km = float(sum(r.trips.b_km.sum() for r in ev.runs))
    odd = float(sum(ev.F[i] * x["dispatches"] for i, x in enumerate(dist)))
    npax = base["n_pax"]
    rec_tours = [(r.trips.b_hours, float(d.c_h[i]) * int(d.V[i]))
                 for i, r in enumerate(ev.runs) if d.c_h[i] is not None and r.trips.b_hours.size]
    p_wait = np.concatenate([r.p_wait for r in ev.runs]) if npax else np.zeros(0)
    insufficient = any(x["n"] == 0 for x in dist)
    worst = lambda key: (None if insufficient else max(x[key] for x in dist))
    return {
        **{k: base[k] for k in ("arm", "track", "policy", "k", "fleet", "V", "c_min", "n_pax",
                                 "provider_total_rate", "provider_nonfleet_rate",
                                 "mean_wait_h", "mean_ride_h", "mean_total_h", "p90_total_h",
                                 "p95_total_h", "p95_wait_h", "max_wait_h",
                                 "late_dispatch_frac", "mean_dispatch_lateness_h",
                                 "pax_vehicle_delay_h", "deferred_frac", "clearance_h_mean",
                                 "clearance_h_max", "post_closing_vehicle_h_per_scen",
                                 "busy_per_horizon_vehicle_hour", "utilization",
                                 "fleet_bound_hit")},
        "fleet_cost_rate": float(ev.ell * d.fleet),
        "insufficient": insufficient,
        "worst_district_p95_wait_min": worst("p95_wait_min"),
        "worst_district_mean_total_min": worst("mean_total_min"),
        "overall_exceed": {f"{t:g}": (float(np.mean(p_wait * 60.0 > t + LIMIT_TOL))
                                      if npax else None) for t in tau_grid},
        "districts": dist,
        "blocks": blocks,
        "route": {"departures_per_h": disp / (S * H), "pax_per_departure": npax / disp if disp else None,
                  "km_per_departure": km / disp if disp else None,
                  "distance_cost_rate": km / (S * H), "odd_cost_rate": odd / (S * H),
                  "fleet_cost_rate": float(ev.ell * d.fleet)},
        "tour_cycle_exceed_frac": (float(np.mean(np.concatenate(
            [h > cyc + 1e-12 for h, cyc in rec_tours]))) if rec_tours else None),
        "weighted_scores_descriptive_only": {"J_hat": base["J_hat"], "S_sys": base["S_sys"]},
    }
