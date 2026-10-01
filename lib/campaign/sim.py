"""Physical service simulators for the campaign (evaluator tp-eval-1).

Two dispatch policies, both district-local with dedicated FIFO queues and
dedicated vehicles:

RECURRING (plan section 2, "Recurring dispatch under backlog")
    Nominal slots c, 2c, ... .  A request is eligible at the first slot strictly
    after its arrival.  Each slot boards at most Q of the oldest unserved
    eligible requests; the rest carry forward in FIFO order.  A slot with no
    eligible request is discarded (no trip).  A slot whose vehicle is not back
    waits; when it departs it still boards only requests that arrived before its
    NOMINAL time.  Slots continue past closing until every in-horizon request
    has boarded, then every vehicle finishes its return.

COUNT (plan section 3, "District-local capacity-triggered dispatch")
    Consecutive FIFO batches of b (= Q in the primary policy).  A full batch is
    ready at its b-th arrival and departs when a district vehicle is free.  At
    closing the residual batch becomes ready.  An optional timeout (external
    sensitivity only) closes a batch at first arrival + timeout.

Because the passengers on each trip depend only on the arrivals, c (or b) and
Q -- never on the fleet -- trips are built once and every fleet size is scored
from them (validation notes B4, B5).  Vehicles leave from and return to the
depot; tours are nearest-neighbour depot -> drop-offs -> depot, the same
construction as lib.geometry.nn_tour.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit


@njit(cache=True)
def _nn_tour(xs, ys, dx, dy, order_out, cum_out):
    n = xs.size
    used = np.zeros(n, np.bool_)
    cx = dx
    cy = dy
    total = 0.0
    for k in range(n):
        best = -1
        bd = np.inf
        for j in range(n):
            if not used[j]:
                d = np.sqrt((xs[j] - cx) ** 2 + (ys[j] - cy) ** 2)
                if d < bd:
                    bd = d
                    best = j
        used[best] = True
        total += bd
        order_out[k] = best
        cum_out[k] = total
        cx = xs[best]
        cy = ys[best]
    total += np.sqrt((cx - dx) ** 2 + (cy - dy) ** 2)
    return total


@njit(cache=True)
def _eligible_slot(ti, c):
    e = int(np.floor(ti / c)) + 1
    while e * c <= ti:
        e += 1
    while e > 1 and (e - 1) * c > ti:
        e -= 1
    return e


@njit(cache=True)
def _recurring_trips(t, x, y, offs, c, Q, dx, dy):
    ntot = t.size
    nsc = offs.size - 1
    b_scen = np.empty(ntot, np.int64)
    b_nom = np.empty(ntot)
    b_n = np.empty(ntot, np.int64)
    b_km = np.empty(ntot)
    b_first = np.empty(ntot, np.int64)
    p_ride = np.empty(ntot)
    p_batch = np.empty(ntot, np.int64)
    p_deferred = np.zeros(ntot, np.bool_)
    p_elig = np.empty(ntot)
    order = np.empty(Q, np.int64)
    cum = np.empty(Q)
    nb = 0
    for s in range(nsc):
        lo = offs[s]
        hi = offs[s + 1]
        i = lo
        m = lo
        slot = 0
        while i < hi:
            e = _eligible_slot(t[i], c)
            if e > slot + 1:
                slot = e
            else:
                slot = slot + 1
            T = slot * c
            while m < hi and t[m] < T:
                m += 1
            cnt = m - i
            if cnt > Q:
                cnt = Q
            km = _nn_tour(x[i:i + cnt], y[i:i + cnt], dx, dy, order[:cnt], cum[:cnt])
            b_scen[nb] = s
            b_nom[nb] = T
            b_n[nb] = cnt
            b_km[nb] = km
            b_first[nb] = i
            for k in range(cnt):
                p_ride[i + order[k]] = cum[k]
            for j in range(i, i + cnt):
                p_batch[j] = nb
                ej = _eligible_slot(t[j], c)
                p_elig[j] = ej * c
                p_deferred[j] = ej < slot
            nb += 1
            i += cnt
    return (b_scen[:nb], b_nom[:nb], b_n[:nb], b_km[:nb], b_first[:nb],
            p_ride, p_batch, p_deferred, p_elig)


@njit(cache=True)
def _count_trips(t, x, y, offs, b, H, timeout, dx, dy):
    ntot = t.size
    nsc = offs.size - 1
    b_scen = np.empty(ntot, np.int64)
    b_nom = np.empty(ntot)
    b_n = np.empty(ntot, np.int64)
    b_km = np.empty(ntot)
    b_first = np.empty(ntot, np.int64)
    b_kind = np.empty(ntot, np.int64)     # 0 full, 1 timeout, 2 closing residual
    p_ride = np.empty(ntot)
    p_batch = np.empty(ntot, np.int64)
    order = np.empty(b, np.int64)
    cum = np.empty(b)
    nb = 0
    for s in range(nsc):
        lo = offs[s]
        hi = offs[s + 1]
        i = lo
        while i < hi:
            full = (i + b - 1 < hi)
            if full and timeout > 0.0 and t[i + b - 1] > t[i] + timeout:
                full = False
            if full:
                cnt = b
                ready = t[i + b - 1]
                kind = 0
            elif timeout > 0.0 and t[i] + timeout < H:
                lim = t[i] + timeout
                cnt = 0
                while i + cnt < hi and cnt < b and t[i + cnt] < lim:
                    cnt += 1
                ready = lim
                kind = 1
            else:
                cnt = hi - i
                if cnt > b:
                    cnt = b
                ready = H
                kind = 2
            km = _nn_tour(x[i:i + cnt], y[i:i + cnt], dx, dy, order[:cnt], cum[:cnt])
            b_scen[nb] = s
            b_nom[nb] = ready
            b_n[nb] = cnt
            b_km[nb] = km
            b_first[nb] = i
            b_kind[nb] = kind
            for k in range(cnt):
                p_ride[i + order[k]] = cum[k]
            for j in range(i, i + cnt):
                p_batch[j] = nb
            nb += 1
            i += cnt
    return (b_scen[:nb], b_nom[:nb], b_n[:nb], b_km[:nb], b_first[:nb],
            b_kind[:nb], p_ride, p_batch)


@njit(cache=True)
def _departures(b_scen, b_nom, b_hours, V):
    nb = b_scen.size
    dep = np.empty(nb)
    vid = np.empty(nb, np.int64)
    ret = np.empty(nb)
    free = np.zeros(V)
    cur = -1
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
        v = 0
        for q in range(V):          # lowest vehicle ID among those available
            if free[q] <= d:
                v = q
                break
        dep[j] = d
        vid[j] = v
        ret[j] = d + b_hours[j]
        free[v] = ret[j]
    return dep, vid, ret


@dataclass
class Trips:
    """Trips of one district under one dispatch rule; fleet independent."""
    policy: str                 # "recurring" | "count"
    param: float                # headway c (h) or batch size b
    b_scen: np.ndarray
    b_nom: np.ndarray           # nominal slot time, or batch-ready time
    b_n: np.ndarray
    b_km: np.ndarray
    b_hours: np.ndarray
    b_kind: np.ndarray          # count: 0 full / 1 timeout / 2 closing
    p_ride_h: np.ndarray
    p_batch: np.ndarray
    p_deferred: np.ndarray
    n_scen: int

    def km_by_scen(self) -> np.ndarray:
        return np.bincount(self.b_scen, weights=self.b_km, minlength=self.n_scen)

    def dispatches_by_scen(self) -> np.ndarray:
        return np.bincount(self.b_scen, minlength=self.n_scen).astype(float)


@dataclass
class DistrictRun:
    """Outcome of one district's trips with a given fleet."""
    trips: Trips
    V: int
    dep: np.ndarray
    vid: np.ndarray
    ret: np.ndarray
    p_wait: np.ndarray
    p_total: np.ndarray
    p_vdelay: np.ndarray
    # per scenario
    s_n: np.ndarray
    s_total: np.ndarray
    s_wait: np.ndarray
    s_ride: np.ndarray
    s_vdelay: np.ndarray
    s_deferred: np.ndarray
    s_km: np.ndarray
    s_disp: np.ndarray
    s_busy: np.ndarray
    s_last_ret: np.ndarray
    s_post_h: np.ndarray
    s_late_disp: np.ndarray
    s_overload: np.ndarray


class DistrictData:
    """The passengers of one district in one scenario set."""

    def __init__(self, sset, members, n_blocks: int, depot_km, speed_kmh: float, Q: int,
                 cache_trips: bool = True):
        # Search builds option tables from each headway's trips and never needs
        # them again; caching them there held ~2 MB per district visited and
        # exhausted memory in the first pilot.  Evaluation keeps the cache.
        self.cache_trips = bool(cache_trips)
        self.members = tuple(sorted(int(m) for m in members))
        mask = np.zeros(int(n_blocks), dtype=bool)
        mask[list(self.members)] = True
        self.idx, self.t, self.x, self.y, self.offs = sset.subset(mask)
        self.n_scen = sset.n_scen
        self.H = float(sset.horizon_h)
        self.depot = np.asarray(depot_km, dtype=float)
        self.speed = float(speed_kmh)
        self.Q = int(Q)
        self.scen = np.repeat(np.arange(self.n_scen), np.diff(self.offs))
        self._trips: Dict[Tuple, Trips] = {}

    @property
    def n_pax(self) -> int:
        return int(self.t.size)

    def recurring(self, c: float) -> Trips:
        key = ("recurring", float(c))
        tr = self._trips.get(key)
        if tr is None:
            if c <= 0:
                raise ValueError("headway must be positive")
            (bs, bn, bc, bk, bf, pr, pb, pd, _pe) = _recurring_trips(
                self.t, self.x, self.y, self.offs, float(c), self.Q,
                self.depot[0], self.depot[1])
            tr = Trips("recurring", float(c), bs, bn, bc, bk, bk / self.speed,
                       np.zeros(bs.size, np.int64), pr / self.speed, pb, pd, self.n_scen)
            if self.cache_trips:
                self._trips[key] = tr
        return tr

    def count(self, b: Optional[int] = None, timeout_h: float = 0.0) -> Trips:
        b = self.Q if b is None else int(b)
        if b > self.Q:
            raise ValueError(f"batch size {b} exceeds the physical capacity {self.Q}")
        key = ("count", b, float(timeout_h))
        tr = self._trips.get(key)
        if tr is None:
            (bs, bn, bc, bk, bf, kind, pr, pb) = _count_trips(
                self.t, self.x, self.y, self.offs, b, self.H, float(timeout_h),
                self.depot[0], self.depot[1])
            tr = Trips("count", float(b), bs, bn, bc, bk, bk / self.speed, kind,
                       pr / self.speed, pb, np.zeros(self.t.size, bool), self.n_scen)
            if self.cache_trips:
                self._trips[key] = tr
        return tr

    def run(self, trips: Trips, V: int) -> DistrictRun:
        V = int(V)
        if V < 1:
            raise ValueError("a district needs at least one vehicle")
        dep, vid, ret = _departures(trips.b_scen, trips.b_nom, trips.b_hours, V)
        ns = self.n_scen
        pb = trips.p_batch
        p_dep = dep[pb] if pb.size else np.zeros(0)
        p_wait = p_dep - self.t
        p_total = p_wait + trips.p_ride_h
        p_vdelay = (dep - trips.b_nom)[pb] if pb.size else np.zeros(0)
        sc = self.scen
        bs = trips.b_scen
        late = (dep - trips.b_nom) > 1e-12
        post = np.maximum(ret - np.maximum(dep, self.H), 0.0)
        last = np.zeros(ns)
        if bs.size:
            np.maximum.at(last, bs, ret)
        return DistrictRun(
            trips=trips, V=V, dep=dep, vid=vid, ret=ret, p_wait=p_wait,
            p_total=p_total, p_vdelay=p_vdelay,
            s_n=np.bincount(sc, minlength=ns).astype(float),
            s_total=np.bincount(sc, weights=p_total, minlength=ns),
            s_wait=np.bincount(sc, weights=p_wait, minlength=ns),
            s_ride=np.bincount(sc, weights=trips.p_ride_h, minlength=ns),
            s_vdelay=np.bincount(sc, weights=p_vdelay, minlength=ns),
            s_deferred=np.bincount(sc, weights=trips.p_deferred.astype(float), minlength=ns),
            s_km=trips.km_by_scen(), s_disp=trips.dispatches_by_scen(),
            s_busy=np.bincount(bs, weights=trips.b_hours, minlength=ns),
            s_last_ret=last,
            s_post_h=np.bincount(bs, weights=post, minlength=ns),
            s_late_disp=np.bincount(bs, weights=late.astype(float), minlength=ns),
            s_overload=np.bincount(bs, weights=(trips.b_n > self.Q).astype(float), minlength=ns),
        )
