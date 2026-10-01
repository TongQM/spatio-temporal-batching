"""Locked-design evaluation on held-out scenarios, and saved records.

A LockedDesign fixes partition, policy, headways and the per-district fleet.
Evaluation never resizes the fleet (plan section 2, "Frozen fleets").  All
reported quantities come from simulated passengers and trips.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from lib.campaign.partition import districts
from lib.campaign.sim import DistrictData, DistrictRun


@dataclass
class LockedDesign:
    arm: str                  # e.g. A, B, D, RC_M, OQ, OD_E, UQ, X_joint ...
    track: str                # M, E or X (external)
    policy: str               # Q, C or D
    labels: tuple
    c_h: List[Optional[float]]
    V: List[int]
    batch: Optional[int] = None
    timeout_h: float = 0.0
    meta: Dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.V)

    @property
    def fleet(self) -> int:
        return int(sum(self.V))

    def to_json(self) -> Dict:
        d = asdict(self)
        d["labels"] = list(self.labels)
        d["k"] = self.k
        d["fleet"] = self.fleet
        return d

    @staticmethod
    def from_json(d: Dict) -> "LockedDesign":
        return LockedDesign(arm=d["arm"], track=d["track"], policy=d["policy"],
                            labels=tuple(d["labels"]), c_h=list(d["c_h"]), V=list(d["V"]),
                            batch=d.get("batch"), timeout_h=d.get("timeout_h", 0.0),
                            meta=d.get("meta", {}))


@dataclass
class DesignEval:
    design: LockedDesign
    runs: List[DistrictRun]
    data: List[DistrictData]
    n_scen: int
    H: float
    Lambda: float
    wr: float
    ell: float
    F: List[float]

    # ----- per scenario x district aggregates (k, S) -----
    def agg(self, name: str) -> np.ndarray:
        return np.vstack([getattr(r, name) for r in self.runs])

    def cost_by_sd(self) -> np.ndarray:
        """Nonfleet provider cost per scenario and district (km + F per dispatch)."""
        return np.vstack([r.s_km + f * r.s_disp for r, f in zip(self.runs, self.F)])

    def metrics(self) -> Dict:
        S, H = self.n_scen, self.H
        cost = self.cost_by_sd()
        n = self.agg("s_n")
        tot = self.agg("s_total")
        N = float(n.sum())
        fleet = self.design.fleet
        d_rate = cost.sum(axis=1) / (S * H)
        d_n = n.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            d_t = tot.sum(axis=1) / d_n
        insufficient = bool(np.any(d_n == 0))
        d_score = d_rate + self.wr * d_t
        J_hat = float(self.ell * fleet + np.max(d_score)) if not insufficient else float("nan")
        nonfleet = float(cost.sum() / (S * H))
        user_rate = float(tot.sum() / (S * H))
        p_tot = np.concatenate([r.p_total for r in self.runs]) if N else np.zeros(0)
        p_wait = np.concatenate([r.p_wait for r in self.runs]) if N else np.zeros(0)
        p_vd = np.concatenate([r.p_vdelay for r in self.runs]) if N else np.zeros(0)
        def q(a, x):
            # inverted CDF: the estimator the bootstrap's weighted_quantile uses
            return float(np.quantile(a, x, method="inverted_cdf")) if a.size else float("nan")
        dist_p90 = [q(r.p_total, 0.90) for r in self.runs]
        dist_p95 = [q(r.p_total, 0.95) for r in self.runs]
        disp = self.agg("s_disp").sum()
        late = self.agg("s_late_disp").sum()
        lateness = np.concatenate([r.dep - r.trips.b_nom for r in self.runs]) \
            if disp else np.zeros(0)
        last = self.agg("s_last_ret").max(axis=0)
        return {
            "arm": self.design.arm, "track": self.design.track,
            "policy": self.design.policy, "k": self.design.k, "fleet": fleet,
            "V": list(self.design.V), "c_min": [None if c is None else c * 60.0
                                                 for c in self.design.c_h],
            "J_hat": J_hat, "insufficient": insufficient,
            "district_score": d_score.tolist(), "district_cost_rate": d_rate.tolist(),
            "district_mean_time_h": d_t.tolist(), "district_n": d_n.tolist(),
            "S_sys": float(self.ell * fleet + nonfleet + self.wr * user_rate),
            "provider_nonfleet_rate": nonfleet,
            "provider_total_rate": float(nonfleet + self.ell * fleet),
            "user_hours_rate": user_rate,
            "n_pax": int(N),
            "mean_wait_h": float(p_wait.mean()) if N else float("nan"),
            "mean_ride_h": float(self.agg("s_ride").sum() / N) if N else float("nan"),
            "mean_walk_h": 0.0,
            "mean_total_h": float(tot.sum() / N) if N else float("nan"),
            "p90_total_h": q(p_tot, 0.90), "p95_total_h": q(p_tot, 0.95),
            "p95_wait_h": q(p_wait, 0.95), "max_wait_h": float(p_wait.max()) if N else float("nan"),
            # undefined when any district is empty, never a silent nanmax
            "max_district_p90_total_h": float(np.max(dist_p90)) if N and not insufficient else float("nan"),
            "max_district_p95_total_h": float(np.max(dist_p95)) if N and not insufficient else float("nan"),
            "dispatches_per_scen": float(disp / S),
            "late_dispatch_frac": float(late / disp) if disp else 0.0,
            "mean_dispatch_lateness_h": float(lateness.mean()) if lateness.size else 0.0,
            "pax_vehicle_delay_h": float(p_vd.mean()) if N else float("nan"),
            "deferred_frac": float(self.agg("s_deferred").sum() / N) if N else 0.0,
            "overloaded_dispatches": int(self.agg("s_overload").sum()),
            "clearance_h_mean": float(np.maximum(last - H, 0.0).mean()),
            "clearance_h_max": float(np.maximum(last - H, 0.0).max()),
            "post_closing_vehicle_h_per_scen": float(self.agg("s_post_h").sum() / S),
            # busy vehicle-hours per vehicle-hour of the arrival horizon; above 1
            # means work ran past closing (backlog), so it is not a utilisation
            "busy_per_horizon_vehicle_hour": float(self.agg("s_busy").sum() / (S * max(H, 1e-12) * fleet)),
            "utilization": float(self.agg("s_busy").sum() /
                                 max((np.maximum(last, H) * fleet).sum(), 1e-12)),
            "fleet_bound_hit": bool(fleet >= self.fleet_cap or max(self.design.V) >= self.vmax),
            "block_mean_total_h": self.block_means(),
        }

    def block_means(self) -> List[Optional[float]]:
        """Mean total time by ORIGINAL block, common across designs (plan section 3)."""
        tot = np.zeros(self.n_blocks)
        cnt = np.zeros(self.n_blocks)
        for r, dd in zip(self.runs, self.data):
            b = self._blk[dd.idx]
            np.add.at(tot, b, r.p_total)
            np.add.at(cnt, b, 1.0)
        return [float(t / c) if c > 0 else None for t, c in zip(tot, cnt)]

    def scenario_arrays(self) -> Dict[str, np.ndarray]:
        """Everything the bootstrap reconstructs from, (k, S) each."""
        return {"cost": self.cost_by_sd(), "n": self.agg("s_n"),
                "tot": self.agg("s_total"), "wait": self.agg("s_wait"),
                "ride": self.agg("s_ride"), "vdelay": self.agg("s_vdelay")}

    def passenger_records(self) -> Dict[str, np.ndarray]:
        cols = {k: [] for k in ("scen", "pid", "block", "district", "arrival", "board",
                                "complete", "wait", "ride", "walk", "total",
                                "vehicle_delay", "deferred")}
        for i, (r, dd) in enumerate(zip(self.runs, self.data)):
            glob = dd.idx
            cols["scen"].append(dd.scen)
            cols["pid"].append(self._pid[glob])
            # original block, so outcomes can be read on fixed blocks (plan v4 2.3)
            cols["block"].append(self._blk[glob])
            cols["district"].append(np.full(dd.n_pax, i))
            cols["arrival"].append(dd.t)
            board = dd.t + r.p_wait
            cols["board"].append(board)
            cols["complete"].append(board + r.trips.p_ride_h)
            cols["wait"].append(r.p_wait)
            cols["ride"].append(r.trips.p_ride_h)
            cols["walk"].append(np.zeros(dd.n_pax))
            cols["total"].append(r.p_total)
            cols["vehicle_delay"].append(r.p_vdelay)
            cols["deferred"].append(r.trips.p_deferred)
        return {k: np.concatenate(v) for k, v in cols.items()}

    def dispatch_records(self) -> Dict[str, np.ndarray]:
        cols = {k: [] for k in ("scen", "dispatch", "district", "vehicle", "nominal",
                                "depart", "return", "n", "capacity", "km", "cost",
                                "post_closing")}
        for i, r in enumerate(self.runs):
            tr = r.trips
            nb = tr.b_scen.size
            cols["scen"].append(tr.b_scen)
            cols["dispatch"].append(np.arange(nb))
            cols["district"].append(np.full(nb, i))
            cols["vehicle"].append(r.vid)
            cols["nominal"].append(tr.b_nom)
            cols["depart"].append(r.dep)
            cols["return"].append(r.ret)
            cols["n"].append(tr.b_n)
            cols["capacity"].append(np.full(nb, self.data[i].Q))
            cols["km"].append(tr.b_km)
            # nonfleet cost of the dispatch: distance plus the district's ODD charge
            cols["cost"].append(tr.b_km + self.F[i])
            cols["post_closing"].append(r.dep >= self.H)
        return {k: np.concatenate(v) for k, v in cols.items()}

    def save(self, folder: str) -> None:
        """Records with times in float32 (hours; ~0.4 ms resolution) and int32 ids."""
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(os.path.join(folder, "passengers.npz"),
                            **_compact(self.passenger_records()))
        np.savez_compressed(os.path.join(folder, "dispatches.npz"),
                            **_compact(self.dispatch_records()))
        np.savez_compressed(os.path.join(folder, "scenario_metrics.npz"), **self.scenario_arrays())


def _compact(cols: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out = {}
    for k, v in cols.items():
        if v.dtype == np.float64:
            out[k] = v.astype(np.float32)
        elif v.dtype.kind in "iu":
            out[k] = v.astype(np.int32)
        else:
            out[k] = v
    return out


def evaluate_locked(inst, sset, design: LockedDesign, P) -> DesignEval:
    dists = districts(design.labels)
    if len(dists) != design.k:
        raise ValueError(f"design {design.arm} lists {design.k} fleets for {len(dists)} districts")
    runs, data, F = [], [], []
    for d, c, V in zip(dists, design.c_h, design.V):
        dd = DistrictData(sset, d, inst.n, inst.depot_km, P.speed, P.Q)
        if design.policy == "Q":
            tr = dd.count(design.batch or P.Q, design.timeout_h)
        else:
            tr = dd.recurring(float(c))
        runs.append(dd.run(tr, int(V)))
        data.append(dd)
        F.append(inst.odd_cost(d))
    ev = DesignEval(design, runs, data, sset.n_scen, sset.horizon_h, sset.Lambda,
                    P.wr, P.ell, F)
    ev._pid = sset.pid
    ev._blk = sset.blk
    ev.n_blocks = inst.n
    ev.fleet_cap = P.fleet_cap
    ev.vmax = P.vmax
    return ev
