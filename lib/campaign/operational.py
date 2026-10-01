"""Track E: nominal empirical operational scores (plan section 3).

    J_hat_r(P, V, C) = ell * sum_i V_i + max_i { c_hat_i + w_r * t_hat_i }

c_hat_i is district i's nonfleet provider cost rate: vehicle-km (1 cost unit per
km) plus F_i per dispatch, summed over every design scenario INCLUDING
post-closing clearance, divided by (number of scenarios x arrival horizon).
t_hat_i is the passenger-weighted mean total time (wait + ride) of the
district's users, pooled over the scenarios before the maximum is taken.

Everything here is read from simulated trips (lib.campaign.sim); no BHH or
block-surrogate quantity enters a score.  Recurring options additionally keep
the planning chance constraints of Track M (V >= v_i(c) from lib.campaign.model),
so primary Track E compares policies INCLUDING their planning requirements
(plan section 2).  Q options need only physical capacity and vehicles.

Fixed-partition problems are solved exactly on the finite option table by the
bottleneck-threshold scan (validation notes B4, B5, C).  A district with no
passenger in the design set has an undefined mean; its options are marked
insufficient and the partition cannot be scored.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit

from lib.campaign.model import MModel, Params
from lib.campaign.sim import DistrictData, _departures

POLICIES = ("Q", "C", "D")
TIE_TOL = 1e-9


def rank_tol(items, score, tie, tol: float = TIE_TOL, limit: Optional[int] = None):
    """Order by score, treating scores within ``tol`` of a group's best as tied.

    Declared tie rule (plan section 3): within the tolerance prefer smaller total
    fleet, then smaller k, then the canonical design; ``tie`` supplies that key.
    ``limit`` stops after that many places; the order of those places is the same.
    Because ``rest`` stays sorted by score, each tie group is a prefix of it.
    """
    rest = sorted(items, key=lambda x: (score(x), tie(x)))
    out = []
    while rest and (limit is None or len(out) < limit):
        best = score(rest[0])
        end = 1
        while end < len(rest) and score(rest[end]) <= best + tol:
            end += 1
        j = min(range(end), key=lambda i: tie(rest[i]))
        out.append(rest.pop(j))
    return out


@njit(cache=True)
def _wait_sum(b_scen, b_nom, b_hours, b_n, V):
    """Sum over passengers of departure time, and whether any trip was late."""
    nb = b_scen.size
    free = np.zeros(V)
    cur = -1
    tot = 0.0
    late = False
    for j in range(nb):
        if b_scen[j] != cur:
            cur = b_scen[j]
            for q in range(V):
                free[q] = 0.0
        fmin = free[0]
        for q in range(1, V):
            if free[q] < fmin:
                fmin = free[q]
        d = b_nom[j] if b_nom[j] > fmin else fmin
        if d > b_nom[j] + 1e-12:
            late = True
        v = 0
        for q in range(V):
            if free[q] <= d:
                v = q
                break
        free[v] = d + b_hours[j]
        tot += d * b_n[j]
    return tot, late


@dataclass
class OptionTable:
    """Options (c_idx, V) of one district: -1 marks the count policy."""
    members: Tuple[int, ...]
    policy: str
    c_idx: np.ndarray
    V: np.ndarray
    cost_rate: np.ndarray
    mean_time: np.ndarray
    n_users: int
    complete: bool = True

    def score(self, wr: float) -> np.ndarray:
        return self.cost_rate + wr * self.mean_time

    def __len__(self):
        return int(self.V.size)


@dataclass
class EDesign:
    labels: Tuple[int, ...]
    policy: str                        # Q, C or D
    c_idx: List[int]                   # -1 for Q
    V: List[int]
    district_scores: List[float]
    J_hat: float
    feasible: bool = True
    reason: str = ""
    S_sys: float = float("nan")        # aggregate score on the same scenarios
    objective: str = "J"               # which score selected it: J (plan) or S

    @property
    def fleet(self) -> int:
        return int(sum(self.V))

    def key(self):
        return (self.labels, self.policy, tuple(self.c_idx), tuple(self.V))


class LRU(OrderedDict):
    """Size-capped mapping; the least recently used entry is dropped."""

    def __init__(self, cap: int):
        super().__init__()
        self.cap = int(cap)

    def get(self, key, default=None):
        if key in self:
            self.move_to_end(key)
            return self[key]
        return default

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.cap:
            self.popitem(last=False)


class TableStore:
    """Passenger subsets and option tables shared by every user-time weight.

    Tables hold cost rates and mean times, not weighted scores, so one store
    serves all w_r of a cell (the planning fleet v_i(c) does not depend on w_r
    either).  Both caches are bounded: a search visits thousands of districts,
    and an unbounded cache exhausted memory in the first pilot.
    """

    def __init__(self, data_cap: int = 512, table_cap: int = 20000):
        self.data = LRU(data_cap)
        self.tables = LRU(table_cap)


class EModel:
    """Option tables and exact fixed-partition solvers for one scenario set."""

    def __init__(self, inst, sset, P: Params, batch: Optional[int] = None,
                 timeout_h: float = 0.0, store: Optional[TableStore] = None):
        self.inst = inst
        self.sset = sset
        self.P = P
        self.batch = int(P.Q if batch is None else batch)
        self.timeout_h = float(timeout_h)
        self.m = MModel(inst, P)
        self.store = store if store is not None else TableStore()
        self._data = self.store.data
        self._tables = self.store.tables
        self.table_hits = 0

    def data(self, members) -> DistrictData:
        key = tuple(sorted(int(m) for m in members))
        dd = self._data.get(key)
        if dd is None:
            dd = DistrictData(self.sset, key, self.inst.n, self.inst.depot_km,
                              self.P.speed, self.P.Q, cache_trips=False)
            self._data[key] = dd
        return dd

    def _rates(self, dd: DistrictData, trips, F: float):
        denom = self.sset.n_scen * self.sset.horizon_h
        return (float(trips.b_km.sum()) + F * trips.b_km.size) / denom

    def table(self, members, policy: str) -> OptionTable:
        key = (tuple(sorted(int(m) for m in members)), "Q" if policy == "Q" else "R",
               self.batch, self.timeout_h)
        tb = self._tables.get(key)
        if tb is not None:
            self.table_hits += 1
            return tb
        members = key[0]
        dd = self.data(members)
        F = self.inst.odd_cost(members)
        N = dd.n_pax
        rows_c, rows_V, rows_cost, rows_t = [], [], [], []
        if N == 0:
            tb = OptionTable(members, key[1], np.zeros(0, int), np.zeros(0, int),
                             np.zeros(0), np.zeros(0), 0, complete=False)
            self._tables[key] = tb
            return tb
        base = float(-dd.t.sum())
        if key[1] == "Q":
            tr = dd.count(self.batch, self.timeout_h)
            ride = float(tr.p_ride_h.sum())
            cost = self._rates(dd, tr, F)
            for V in range(1, self.P.vmax + 1):
                s, late = _wait_sum(tr.b_scen, tr.b_nom, tr.b_hours, tr.b_n, V)
                rows_c.append(-1); rows_V.append(V); rows_cost.append(cost)
                rows_t.append((s + base + ride) / N)
                if not late:
                    break
        else:
            vmin = self.m.curves(members).v
            for ci, c in enumerate(self.P.menu_h):
                if not np.isfinite(vmin[ci]):
                    continue
                tr = dd.recurring(float(c))
                ride = float(tr.p_ride_h.sum())
                cost = self._rates(dd, tr, F)
                for V in range(int(vmin[ci]), self.P.vmax + 1):
                    s, late = _wait_sum(tr.b_scen, tr.b_nom, tr.b_hours, tr.b_n, V)
                    rows_c.append(ci); rows_V.append(V); rows_cost.append(cost)
                    rows_t.append((s + base + ride) / N)
                    if not late:
                        break
        cost = np.asarray(rows_cost, float)
        t = np.asarray(rows_t, float)
        tb = OptionTable(members, key[1], np.asarray(rows_c, int), np.asarray(rows_V, int),
                         cost, t, N)
        self._tables[key] = tb
        return tb

    # ------------------------------------------------------------------
    def _scan(self, tables: Sequence[OptionTable], masks=None):
        """Threshold scan: least fleet per district with score <= t."""
        per = []
        allT = []
        for i, tb in enumerate(tables):
            sel = np.ones(len(tb), bool) if masks is None else masks[i]
            if not sel.any():
                return None
            s, V = tb.score(self.P.wr)[sel], tb.V[sel]
            idx = np.nonzero(sel)[0]
            o = np.lexsort((V, s))
            s, V, idx = s[o], V[o], idx[o]
            per.append((s, V, idx, np.minimum.accumulate(V)))
            allT.append(s)
        T = np.unique(np.concatenate(allT))
        tot = np.zeros(T.size)
        for s, V, idx, pm in per:
            pos = np.searchsorted(s, T, side="right") - 1
            tot += np.where(pos >= 0, pm[np.maximum(pos, 0)], np.inf)
        ok = np.isfinite(tot) & (tot <= self.P.fleet_cap)
        if not ok.any():
            return None
        return per, T, tot, ok

    def _pick(self, per, t):
        choice = []
        for s, V, idx, pm in per:
            pos = np.searchsorted(s, t, side="right") - 1
            vmin = pm[pos]
            cand = np.nonzero(V[:pos + 1] == vmin)[0]
            choice.append(int(idx[cand[np.argmin(s[cand])]]))
        return choice

    def _design(self, labels, policy, tables, choice) -> EDesign:
        scores = [float(tb.score(self.P.wr)[j]) for tb, j in zip(tables, choice)]
        V = [int(tb.V[j]) for tb, j in zip(tables, choice)]
        c = [int(tb.c_idx[j]) for tb, j in zip(tables, choice)]
        return EDesign(tuple(labels), policy, c, V, scores,
                       float(self.P.ell * sum(V) + max(scores)))

    def solve(self, labels, dists, policy: str, n_alt: int = 0):
        """Exact fixed-partition optimum; optionally the n_alt next distinct designs."""
        tables = [self.table(d, policy) for d in dists]
        if any(tb.n_users == 0 for tb in tables):
            return EDesign(tuple(labels), policy, [], [], [], np.inf, False,
                           "insufficient evidence: a district has no design-set passenger"), []
        cands: List[EDesign] = []
        if policy in ("Q", "D"):
            sc = self._scan(tables)
            if sc is None:
                return EDesign(tuple(labels), policy, [], [], [], np.inf, False,
                               "no option set within the fleet domain"), []
            per, T, tot, ok = sc
            val = np.where(ok, self.P.ell * tot + T, np.inf)
            order = np.lexsort((T, tot, np.round(val, 9)))
            # every feasible threshold yields one design (least fleet, then each
            # district's own best score); the shortlist is the best distinct ones
            lim = order.size if n_alt > 0 else 1
            for o in order[:lim]:
                if not ok[o]:
                    break
                cands.append(self._design(labels, policy, tables, self._pick(per, T[o])))
        else:  # common headway
            common = set(tables[0].c_idx.tolist())
            for tb in tables[1:]:
                common &= set(tb.c_idx.tolist())
            for ci in sorted(common):
                masks = [tb.c_idx == ci for tb in tables]
                sc = self._scan(tables, masks)
                if sc is None:
                    continue
                per, T, tot, ok = sc
                val = np.where(ok, self.P.ell * tot + T, np.inf)
                o = int(np.lexsort((T, tot, np.round(val, 9)))[0])
                cands.append(self._design(labels, policy, tables, self._pick(per, T[o])))
            if not cands:
                return EDesign(tuple(labels), policy, [], [], [], np.inf, False,
                               "no common headway feasible for every district"), []
        uniq = {}
        for d in cands:
            if d.key() not in uniq:
                uniq[d.key()] = d
        ranked = rank_tol(list(uniq.values()), lambda d: d.J_hat, lambda d: (d.fleet, d.key()))
        return ranked[0], ranked[1:1 + n_alt]

    def score_design(self, design: EDesign, dists) -> float:
        """Re-score a fixed design (partition, c, V) on this model's scenarios."""
        vals = []
        for d, ci, V in zip(dists, design.c_idx, design.V):
            dd = self.data(d)
            if dd.n_pax == 0:
                return np.nan
            tr = dd.count(self.batch, self.timeout_h) if ci < 0 else dd.recurring(float(self.P.menu_h[ci]))
            s, _ = _wait_sum(tr.b_scen, tr.b_nom, tr.b_hours, tr.b_n, int(V))
            t = (s - float(dd.t.sum()) + float(tr.p_ride_h.sum())) / dd.n_pax
            vals.append(self._rates(dd, tr, self.inst.odd_cost(d)) + self.P.wr * t)
        return float(self.P.ell * sum(design.V) + max(vals))

    # ------------------------------------------------------------------
    # Track S (labelled sensitivity): the partition-invariant system score
    #   S_sys = ell * sum V + sum_i cost_rate_i + w * sum_i user_hours_rate_i
    # is a SUM over districts, so the fixed-partition problem separates and a
    # dynamic programme over the fleet budget solves it exactly.
    # ------------------------------------------------------------------
    def _uh(self, tb: OptionTable) -> np.ndarray:
        return tb.mean_time * tb.n_users / (self.sset.n_scen * self.sset.horizon_h)

    def _sys_terms(self, tb: OptionTable) -> np.ndarray:
        return tb.cost_rate + self.P.wr * self._uh(tb) + self.P.ell * tb.V

    def solve_sys(self, labels, dists, policy: str):
        tables = [self.table(d, policy) for d in dists]
        if any(tb.n_users == 0 for tb in tables):
            return EDesign(tuple(labels), policy, [], [], [], np.inf, False,
                           "insufficient evidence: a district has no design-set passenger",
                           objective="S")
        cap = self.P.fleet_cap
        groups = [None] if policy in ("Q", "D") else sorted(
            set.intersection(*[set(tb.c_idx.tolist()) for tb in tables]))
        best = None
        for ci in groups:
            # per district and fleet size, the cheapest option
            per = []
            for tb in tables:
                sel = np.ones(len(tb), bool) if ci is None else (tb.c_idx == ci)
                terms = self._sys_terms(tb)
                row = {}
                for j in np.nonzero(sel)[0]:
                    v = int(tb.V[j])
                    if v not in row or terms[j] < terms[row[v]] - 1e-15:
                        row[v] = j
                per.append(row)
            if any(not r for r in per):
                continue
            # DP over districts: f[F] = (value, choices)
            f = {0: (0.0, [])}
            for tb, row in zip(tables, per):
                terms = self._sys_terms(tb)
                g = {}
                for F, (val, ch) in f.items():
                    for v, j in row.items():
                        F2 = F + v
                        if F2 > cap:
                            continue
                        nv = val + terms[j]
                        if F2 not in g or nv < g[F2][0] - 1e-12:
                            g[F2] = (nv, ch + [j])
                f = g
                if not f:
                    break
            if not f:
                continue
            F, (val, ch) = min(f.items(), key=lambda kv: (round(kv[1][0], 9), kv[0]))
            if best is None or (round(val, 9), F) < (round(best[0], 9), best[1]):
                best = (val, F, ch)
        if best is None:
            return EDesign(tuple(labels), policy, [], [], [], np.inf, False,
                           "no option set within the fleet domain", objective="S")
        d = self._design(labels, policy, tables, best[2])
        d.S_sys = float(best[0])
        d.objective = "S"
        return d

    def score_design_sys(self, design: EDesign, dists) -> float:
        tot = self.P.ell * sum(design.V)
        denom = self.sset.n_scen * self.sset.horizon_h
        for d, ci, V in zip(dists, design.c_idx, design.V):
            dd = self.data(d)
            if dd.n_pax == 0:
                return np.nan
            tr = dd.count(self.batch, self.timeout_h) if ci < 0 else dd.recurring(float(self.P.menu_h[ci]))
            s, _ = _wait_sum(tr.b_scen, tr.b_nom, tr.b_hours, tr.b_n, int(V))
            uh = (s - float(dd.t.sum()) + float(tr.p_ride_h.sum())) / denom
            tot += self._rates(dd, tr, self.inst.odd_cost(d)) + self.P.wr * uh
        return float(tot)



def _time_at_fleet(tb: OptionTable, ci: int, V: int):
    """(cost_rate, mean_time) of headway ci (or -1 for Q) with exactly V vehicles.

    Tables stop adding vehicles once no trip is late; beyond that point the
    mean time cannot change, so the last row stands for every larger fleet.
    Returns None when V is below the planning minimum for this headway.
    """
    rows = np.nonzero(tb.c_idx == ci)[0]
    if rows.size == 0:
        return None
    Vs = tb.V[rows]
    if V < Vs.min():
        return None
    hit = rows[Vs == V]
    j = int(hit[0]) if hit.size else int(rows[np.argmax(Vs)])
    if not hit.size and V < Vs.max():
        return None
    return float(tb.cost_rate[j]), float(tb.mean_time[j])


def solve_sys_fixed_fleet(em: "EModel", labels, dists, V: Sequence[int], policy: str) -> EDesign:
    """Best timing under the aggregate score when the fleet is held fixed.

    Used by the external matched controls: a partition and its fleet are
    frozen and only the remaining timing choice is optimised (plan section 4).
    """
    tables = [em.table(d, policy) for d in dists]
    if any(tb.n_users == 0 for tb in tables):
        return EDesign(tuple(labels), policy, [], list(V), [], np.inf, False,
                       "insufficient evidence", objective="S")
    denom = em.sset.n_scen * em.sset.horizon_h
    wr, ell = em.P.wr, em.P.ell

    def term(tb, ci, v):
        r = _time_at_fleet(tb, ci, v)
        if r is None:
            return None
        cost, t = r
        return cost + wr * t * tb.n_users / denom + ell * v, cost + wr * t
    if policy == "Q":
        choice = [-1] * len(tables)
    elif policy == "D":
        choice = []
        for tb, v in zip(tables, V):
            best = None
            for ci in sorted(set(tb.c_idx.tolist())):
                x = term(tb, ci, v)
                if x is not None and (best is None or x[0] < best[0] - 1e-12):
                    best = (x[0], ci)
            if best is None:
                return EDesign(tuple(labels), policy, [], list(V), [], np.inf, False,
                               "no headway meets the planning constraints at this fleet",
                               objective="S")
            choice.append(best[1])
    else:
        common = set.intersection(*[set(tb.c_idx.tolist()) for tb in tables])
        best = None
        for ci in sorted(common):
            xs = [term(tb, ci, v) for tb, v in zip(tables, V)]
            if any(x is None for x in xs):
                continue
            tot = sum(x[0] for x in xs)
            if best is None or tot < best[0] - 1e-12:
                best = (tot, ci)
        if best is None:
            return EDesign(tuple(labels), policy, [], list(V), [], np.inf, False,
                           "no common headway meets the planning constraints at this fleet",
                           objective="S")
        choice = [best[1]] * len(tables)
    parts = [term(tb, ci, v) for tb, ci, v in zip(tables, choice, V)]
    if any(p is None for p in parts):
        return EDesign(tuple(labels), policy, [], list(V), [], np.inf, False,
                       "fleet outside the option table", objective="S")
    scores = [p[1] for p in parts]
    d = EDesign(tuple(labels), policy, list(choice), [int(v) for v in V], scores,
                float(ell * sum(V) + max(scores)), objective="S")
    d.S_sys = float(sum(p[0] for p in parts))
    return d
