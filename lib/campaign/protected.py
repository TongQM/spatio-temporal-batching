"""Minimum provider cost subject to empirical service limits in every district.

This is a separate experimental objective. It retains the campaign's physical
dispatch semantics, recurring capacity constraint, and BHH return-time planning
filter. The service limits use actual simulated passengers; they are sample
constraints, not statistical certificates for future demand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import List, Tuple

import numpy as np

from lib.campaign.operational import EModel, LRU, TableStore, TIE_TOL
from lib.campaign.partition import canonical, districts, is_connected
from lib.campaign.sim import _departures


@dataclass(frozen=True)
class ServiceLimits:
    mean_total_min: float
    p95_wait_min: float

    def __post_init__(self):
        for name in ("mean_total_min", "p95_wait_min"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)


@dataclass
class ProtectedDesign:
    labels: Tuple[int, ...]
    policy: str
    c_idx: List[int]
    V: List[int]
    provider_cost: float
    feasible: bool = True
    reason: str = ""
    district_mean_total_h: List[float] = field(default_factory=list)
    district_p95_wait_h: List[float] = field(default_factory=list)

    @property
    def fleet(self):
        return int(sum(self.V))

    def key(self):
        return (self.labels, self.policy, tuple(self.c_idx), tuple(self.V))


@dataclass
class ProtectedTable:
    members: Tuple[int, ...]
    policy: str
    c_idx: np.ndarray
    V: np.ndarray
    cost_rate: np.ndarray
    mean_total_h: np.ndarray
    p95_wait_h: np.ndarray
    n_users: int

    def __len__(self):
        return int(self.V.size)


class ProtectedStore(TableStore):
    """Share unweighted outcomes across limits; bind to one input configuration.

    Unlike an ordinary EModel TableStore, this cache checks its provenance.
    Inputs must remain immutable while a model is in use. A new constructor
    detects changed input arrays even when an old scenario digest is reused.
    """
    def __init__(self, data_cap=512, table_cap=20000, fixed_cap=40000):
        super().__init__(data_cap, table_cap)
        self.fixed = LRU(fixed_cap)
        self.provenance = None


def _provenance(inst, sset, p):
    h = hashlib.sha256(b"protected-operational-v1")
    for array in (inst.pos_km, inst.area_km2, inst.prob, inst.depot_km,
                  inst.depot_dist, inst.omega, sset.t, sset.x, sset.y,
                  sset.blk, sset.offsets):
        a = np.ascontiguousarray(array)
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    h.update(repr((inst.n, float(inst.odd_scale), sset.n_scen,
                   float(sset.horizon_h), float(sset.Lambda), float(p.Lambda),
                   p.Q, float(p.eps), float(p.speed), float(p.beta), p.vmax,
                   p.fleet_cap, tuple(float(c) for c in p.menu_min))).encode())
    return h.hexdigest()


def _validate_policy(policy):
    if policy not in ("Q", "C", "D"):
        raise ValueError("policy must be Q, C or D")


class ProtectedModel(EModel):
    """Exact finite-option solver for a fixed connected partition.

    Reuse a ProtectedStore in new models to evaluate several service limits
    cheaply. Cost weights and limits never enter the cached operational data.
    """
    def __init__(self, inst, sset, P, limits, batch=None, timeout_h=0.0, store=None):
        if not isinstance(limits, ServiceLimits):
            raise TypeError("limits must be ServiceLimits")
        b = P.Q if batch is None else batch
        if not math.isfinite(float(b)) or int(b) != b or not 1 <= int(b) <= P.Q:
            raise ValueError("batch must be an integer between 1 and physical capacity")
        if not math.isfinite(float(timeout_h)) or timeout_h < 0:
            raise ValueError("timeout_h must be finite and nonnegative")
        if not math.isfinite(float(P.ell)) or P.ell < 0:
            raise ValueError("fleet cost must be finite and nonnegative")
        if sset.n_scen <= 0 or sset.horizon_h <= 0:
            raise ValueError("positive scenario count and horizon required")
        store = ProtectedStore() if store is None else store
        if not isinstance(store, ProtectedStore):
            raise TypeError("shared store must be a ProtectedStore")
        provenance = _provenance(inst, sset, P)
        if store.provenance not in (None, provenance):
            raise ValueError("shared protected cache has incompatible provenance")
        store.provenance = provenance
        super().__init__(inst, sset, P, int(b), float(timeout_h), store)
        self.limits = limits

    def _table_key(self, members, policy):
        _validate_policy(policy)
        return (tuple(sorted(int(x) for x in members)),
                "Q" if policy == "Q" else "R", self.batch, self.timeout_h)

    def _measure(self, dd, tr, V):
        dep, _, _ = _departures(tr.b_scen, tr.b_nom, tr.b_hours, int(V))
        wait = dep[tr.p_batch] - dd.t
        return (float(np.mean(wait + tr.p_ride_h)),
                float(np.quantile(wait, .95, method="inverted_cdf")),
                not bool(np.any(dep - tr.b_nom > 1e-12)))

    def table(self, members, policy):
        key = self._table_key(members, policy)
        cached = self._tables.get(key)
        if cached is not None:
            self.table_hits += 1
            return cached
        dd = self.data(key[0])
        rows = []
        if dd.n_pax:
            vmin = None if policy == "Q" else self.m.curves(key[0]).v
            choices = [(-1, 1)] if policy == "Q" else [
                (ci, int(v)) for ci, v in enumerate(vmin) if np.isfinite(v)]
            for ci, first in choices:
                tr = (dd.count(self.batch, self.timeout_h) if ci < 0 else
                      dd.recurring(float(self.P.menu_h[ci])))
                cost = self._rates(dd, tr, self.inst.odd_cost(key[0]))
                for v in range(first, self.P.vmax + 1):
                    mean, tail, no_delay = self._measure(dd, tr, v)
                    rows.append((ci, v, cost, mean, tail))
                    self.store.fixed[(key, ci, v)] = (cost, mean, tail)
                    # Beyond this fleet every user's departure is unchanged;
                    # extra vehicles are dominated, including at zero fleet price.
                    if no_delay:
                        break
        a = np.asarray(rows, dtype=float).reshape(-1, 5)
        tb = ProtectedTable(key[0], key[1], a[:, 0].astype(int), a[:, 1].astype(int),
                            a[:, 2], a[:, 3], a[:, 4], dd.n_pax)
        self._tables[key] = tb
        return tb

    def _allowed(self, mean, tail):
        return ((np.asarray(mean) * 60 <= self.limits.mean_total_min + 1e-9) &
                (np.asarray(tail) * 60 <= self.limits.p95_wait_min + 1e-9))

    def _partition(self, labels, dists):
        labels = canonical(labels)
        ds = [tuple(sorted(int(x) for x in d)) for d in dists]
        if len(labels) != self.inst.n or ds != districts(labels):
            raise ValueError("districts must match canonical label membership and order")
        if not ds or any(not is_connected(d, self.inst.neighbors) for d in ds):
            raise ValueError("partition must have nonempty connected districts")
        return labels, ds

    @staticmethod
    def _prefer(value, tie, incumbent):
        return (incumbent is None or value < incumbent[0] - TIE_TOL or
                (abs(value - incumbent[0]) <= TIE_TOL and tie < incumbent[1]))

    def solve(self, labels, dists, policy):
        _validate_policy(policy)
        labels, ds = self._partition(labels, dists)
        def failure(reason):
            return ProtectedDesign(labels, policy, [], [], float("inf"), False, reason)
        tables = [self.table(d, policy) for d in ds]
        if any(tb.n_users == 0 for tb in tables):
            return failure("empty district: insufficient empirical service evidence")
        eligible = [np.nonzero(self._allowed(tb.mean_total_h, tb.p95_wait_h))[0]
                    for tb in tables]
        if any(ix.size == 0 for ix in eligible):
            return failure("no planning-feasible option meets every district service limit")
        groups = [None] if policy != "C" else sorted(set.intersection(*[
            set(tb.c_idx[ix].tolist()) for tb, ix in zip(tables, eligible)]))
        best = None
        for common in groups:
            # At a fixed local fleet, retain cheapest service-feasible option.
            local = []
            for tb, ix in zip(tables, eligible):
                row = {}
                for j in ix:
                    if common is not None and tb.c_idx[j] != common:
                        continue
                    v, ci = int(tb.V[j]), int(tb.c_idx[j])
                    value = float(tb.cost_rate[j] + self.P.ell * v)
                    if self._prefer(value, (ci,), row.get(v)):
                        row[v] = (value, (ci,), int(j))
                local.append(row)
            # State: total fleet -> (cost, canonical schedule/fleet tie key, rows).
            states = {0: (0.0, ((), ()), ())}
            for tb, row in zip(tables, local):
                next_states = {}
                for fleet, (value, tie, chosen) in states.items():
                    for v, (add, _, j) in row.items():
                        f = fleet + v
                        if f > self.P.fleet_cap:
                            continue
                        ntie = (tie[0] + (int(tb.c_idx[j]),), tie[1] + (v,))
                        if self._prefer(value + add, ntie, next_states.get(f)):
                            next_states[f] = (value + add, ntie, chosen + (j,))
                states = next_states
            for fleet, (value, tie, chosen) in states.items():
                full_tie = (fleet, tie[0], tie[1])
                if self._prefer(value, full_tie, best):
                    best = (value, full_tie, chosen)
        if best is None:
            return failure("no service-feasible schedule within the shared fleet cap")
        choices = list(zip(tables, best[2]))
        return ProtectedDesign(labels, policy,
                               [int(tb.c_idx[j]) for tb, j in choices],
                               [int(tb.V[j]) for tb, j in choices], best[0],
                               district_mean_total_h=[float(tb.mean_total_h[j]) for tb, j in choices],
                               district_p95_wait_h=[float(tb.p95_wait_h[j]) for tb, j in choices])

    def design_metrics(self, design, dists):
        """Reevaluate a fixed design on this model's scenarios, without resizing.

        provider_cost stays an actual cost when service fails; score_design
        returns infinity for such designs. This is empirical validation only.
        """
        _validate_policy(design.policy)
        _, ds = self._partition(design.labels, dists)
        bad = {"feasible": False, "reason": "design outside the planning/fleet domain",
               "provider_cost": float("inf"), "district_mean_total_h": [],
               "district_p95_wait_h": []}
        if not design.feasible or len(design.V) != len(ds) or len(design.c_idx) != len(ds):
            return bad
        if any(int(v) != v or v < 1 or v > self.P.vmax for v in design.V):
            return bad
        if sum(design.V) > self.P.fleet_cap:
            return bad
        if design.policy == "C" and len(set(design.c_idx)) > 1:
            return bad
        costs, means, tails = [], [], []
        for d, ci, v in zip(ds, design.c_idx, design.V):
            if int(ci) != ci:
                return bad
            ci, v = int(ci), int(v)
            if design.policy == "Q":
                if ci != -1:
                    return bad
            elif ci < 0 or ci >= len(self.P.menu_min) or not v >= self.m.curves(d).v[ci]:
                return bad
            key = self._table_key(d, design.policy)
            val = self.store.fixed.get((key, ci, v))
            if val is None:
                dd = self.data(d)
                if not dd.n_pax:
                    return dict(bad, reason="empty district: insufficient empirical service evidence")
                tr = (dd.count(self.batch, self.timeout_h) if ci < 0 else
                      dd.recurring(float(self.P.menu_h[ci])))
                cost = self._rates(dd, tr, self.inst.odd_cost(d))
                mean, tail, _ = self._measure(dd, tr, v)
                val = (cost, mean, tail)
                self.store.fixed[(key, ci, v)] = val
            cost, mean, tail = val
            costs.append(cost)
            means.append(mean)
            tails.append(tail)
        feasible = bool(np.all(self._allowed(means, tails)))
        return {"provider_cost": float(sum(costs) + self.P.ell * sum(design.V)),
                "district_mean_total_h": means, "district_p95_wait_h": tails,
                "feasible": feasible,
                "reason": "" if feasible else "empirical district service limit exceeded"}

    def score_design(self, design, dists):
        metrics = self.design_metrics(design, dists)
        return metrics["provider_cost"] if metrics["feasible"] else float("inf")
