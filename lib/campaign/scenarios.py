"""Demand scenario sets with disjoint seed namespaces and stable identities.

Every set is partition independent (drawn over the whole region by
lib.crn.sample_demand_scenarios), so any two arms that read the same set see
the same passengers.  A passenger is identified by (set, scenario, pid) where
pid is the passenger's rank by arrival time inside its scenario; district
labels never enter the identity, so passengers can be matched across policies.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from lib.crn import sample_demand_scenarios

# Disjoint namespaces (plan section 5).  "optimization" seeds the search RNG
# and never draws demand.
NAMESPACES = ("pilot", "pilot-design", "pilot-validation", "pilot-eval", "design",
              "calibration", "validation", "test", "coverage", "external-design",
              "external-validation", "external-test", "protected-design",
              "protected-validation", "protected-test",
              # plan v4 (cost with service protection): fresh splits, a development
              # stream for the runtime preflight, and the inference-audit stream
              "csp-v4-design", "csp-v4-validation", "csp-v4-test", "csp-v4-dev",
              "csp-v4-inference")
# Namespaces whose draws were inspected before plan v4 froze its configuration.
INSPECTED_NAMESPACES = NAMESPACES[:15]


def demand_key(inst) -> str:
    """Hash of what the demand draw depends on: blocks, footprint, masses."""
    h = hashlib.sha256()
    h.update(repr(list(inst.block_ids)).encode())
    for arr in (inst.pos_km, inst.area_km2, inst.prob):
        h.update(np.ascontiguousarray(np.round(arr, 12)).tobytes())
    return h.hexdigest()[:16]


def scenario_seed(namespace: str, dkey: str, Lambda: float, horizon_h: float,
                  salt: str = "") -> int:
    """Seed of one draw.  ``salt`` separates independent draws in one namespace
    (the inference audit's datasets); the default keeps every old seed."""
    if namespace not in NAMESPACES:
        raise ValueError(f"unknown namespace {namespace!r}")
    s = f"{namespace}|{dkey}|{float(Lambda):.6g}|{float(horizon_h):.6g}"
    if salt:
        s += f"|{salt}"
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


@dataclass
class ScenarioSet:
    namespace: str
    seed: int
    Lambda: float
    horizon_h: float
    n_scen: int
    # concatenated over scenarios, sorted by (scenario, arrival time)
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    blk: np.ndarray
    scen: np.ndarray
    pid: np.ndarray
    offsets: np.ndarray          # (n_scen + 1,)
    digest: str

    @property
    def n_pax(self) -> int:
        return int(self.t.size)

    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)

    def subset(self, member_mask: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Passengers whose block is in the mask, still sorted, with offsets."""
        m = member_mask[self.blk]
        idx = np.nonzero(m)[0]
        sc = self.scen[idx]
        offs = np.zeros(self.n_scen + 1, dtype=np.int64)
        np.add.at(offs, sc + 1, 1)
        offs = np.cumsum(offs)
        return idx, self.t[idx], self.x[idx], self.y[idx], offs

    def resampled(self, idx: np.ndarray) -> "ScenarioSet":
        """Scenario bootstrap helper: a set built from scenario indices."""
        parts = [np.arange(self.offsets[s], self.offsets[s + 1]) for s in idx]
        sel = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        counts = np.array([self.offsets[s + 1] - self.offsets[s] for s in idx])
        offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        scen = np.repeat(np.arange(len(idx)), counts)
        return ScenarioSet(self.namespace, self.seed, self.Lambda, self.horizon_h,
                           len(idx), self.t[sel], self.x[sel], self.y[sel],
                           self.blk[sel], scen, self.pid[sel], offs,
                           self.digest + ":resampled")


_CACHE: Dict[Tuple, ScenarioSet] = {}


def make_scenarios(inst, namespace: str, Lambda: float, horizon_h: float,
                   n_scen: int, seed_key: str = None, salt: str = "") -> ScenarioSet:
    """Draw ``n_scen`` scenarios.

    ``seed_key`` replaces the instance's demand key in the SEED only, to couple
    two instances that differ in their demand masses (plan v4 section 5.2): the
    sampler spends a fixed number of uniforms per passenger, so a shared seed
    gives the same counts and arrival times and quantile-coupled blocks.  The
    digest still hashes the realised arrays.
    """
    dkey = demand_key(inst)
    key = (namespace, dkey, float(Lambda), float(horizon_h), int(n_scen), seed_key, salt)
    if key in _CACHE:
        return _CACHE[key]
    seed = scenario_seed(namespace, dkey if seed_key is None else seed_key, Lambda,
                         horizon_h, salt)
    ds = sample_demand_scenarios(inst.sampler_geodata(),
                                 dict(zip(inst.block_ids, inst.prob.tolist())),
                                 Lambda=float(Lambda), horizon_h=float(horizon_h),
                                 n_scenarios=int(n_scen), seed=seed,
                                 block_ids=list(inst.block_ids))
    ts, xs, ys, bs, ss, ps = [], [], [], [], [], []
    for s in range(len(ds)):
        n = len(ds.times[s])
        ts.append(np.asarray(ds.times[s], dtype=float))
        xs.append(ds.scenarios[s][:, 0] if n else np.zeros(0))
        ys.append(ds.scenarios[s][:, 1] if n else np.zeros(0))
        bs.append(np.asarray(ds.block_of[s], dtype=np.int64))
        ss.append(np.full(n, s, dtype=np.int64))
        ps.append(np.arange(n, dtype=np.int64))
    t = np.concatenate(ts); x = np.concatenate(xs); y = np.concatenate(ys)
    blk = np.concatenate(bs); scen = np.concatenate(ss); pid = np.concatenate(ps)
    offs = np.concatenate([[0], np.cumsum([len(a) for a in ts])]).astype(np.int64)
    h = hashlib.sha256()
    for arr in (t, x, y, blk, offs):
        h.update(np.ascontiguousarray(arr).tobytes())
    out = ScenarioSet(namespace, seed, float(Lambda), float(horizon_h), int(n_scen),
                      t, x, y, blk, scen, pid, offs, h.hexdigest()[:16])
    _CACHE[key] = out
    return out
