"""Search-attribution audit (plan section 3, point 1) and coverage audit (section 5).

SEARCH AUDIT.  For each predeclared cell and optimisation seed, run two equal
passes at four times the primary budget in total (400 restarts / 1200 s per
optimised arm and seed), with reciprocal starts:

    pass 1: A <- starts {primary A, primary D partition scored as a common
            schedule}; B1 = differentiated schedule on A1's partition;
            D <- starts {primary D, B1's partition}
    pass 2: A <- starts {A1, D1's partition}; B2 from A2;
            D <- starts {D1, B2's partition}

Audited A is chosen by its own objective only; B is rebuilt from it and kept
in D's candidate set (a B design is a D design).  The final D partition is
also scored as a common schedule: if that beats audited A, remaining search
error is flagged.  Original and audited gaps are saved side by side.

COVERAGE AUDIT.  Generated scenario aggregates with KNOWN population district
scores, for distinct, tied and near-tied bottlenecks, unequal district demand
and matched-arm dependence.  Checks the percentile (diagnostic) and the
projection (formal) intervals for an arm's J, a two-arm contrast and a
four-arm interaction, plus a ratio mean and a pooled 95th percentile.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Dict, List

import numpy as np
from scipy import optimize, stats as sps

from lib.campaign.cells import Config, m_search
from lib.campaign.model import MModel
from lib.campaign.partition import districts
from lib.campaign.stats import boot_arm, district_theta, interval, multiplicities, weighted_quantile


# ---------------------------------------------------------------- search audit
def search_audit_seed(inst, P, k: int, seed: int, primary_A, primary_D, ref_lab, cfg: Config) -> Dict:
    m = MModel(inst, P)
    half = replace(cfg, max_restarts=2 * cfg.max_restarts, time_cap=2 * cfg.time_cap)
    t0 = time.perf_counter()
    J = lambda lab, pol: m.schedule(districts(lab), pol).J
    A_prev, D_prev = tuple(primary_A), tuple(primary_D)
    passes = []
    for p in (1, 2):
        s = seed * 1000 + p
        a = m_search(inst, P, k, "C", s, half, warm=[A_prev, D_prev, ref_lab])
        A_lab = a["labels"] if a["labels"] is not None else A_prev
        if J(A_prev, "C") < J(A_lab, "C") - 1e-9:
            A_lab = A_prev
        b_lab = A_lab
        d = m_search(inst, P, k, "D", s, half, warm=[D_prev, b_lab])
        D_lab = d["labels"] if d["labels"] is not None else D_prev
        if J(D_prev, "D") < J(D_lab, "D") - 1e-9:
            D_lab = D_prev
        passes.append({"pass": p, "A": J(A_lab, "C"), "B": J(b_lab, "D"), "D": J(D_lab, "D"),
                       "A_restarts": a["status"].get("restarts"), "D_restarts": d["status"].get("restarts"),
                       "A_status": a["status"].get("status"), "D_status": d["status"].get("status")})
        A_prev, D_prev = A_lab, D_lab
    A_aud = A_prev
    B_aud = A_aud
    D_aud = D_prev if J(D_prev, "D") <= J(B_aud, "D") + 1e-12 else B_aud
    common_of_D = m.schedule(districts(D_aud), "C")
    oA, oB, oD = J(primary_A, "C"), J(primary_A, "D"), J(primary_D, "D")
    aA, aB, aD = J(A_aud, "C"), J(B_aud, "D"), J(D_aud, "D")
    return {"seed": seed, "primary": {"A": oA, "B": oB, "D": oD, "A-B": oA - oB, "B-D": oB - oD},
            "audited": {"A": aA, "B": aB, "D": aD, "A-B": aA - aB, "B-D": aB - aD,
                        "A_labels": list(A_aud), "D_labels": list(D_aud)},
            "search_error_flag": bool(common_of_D.feasible and common_of_D.J < aA - 1e-9),
            "passes": passes, "runtime_s": time.perf_counter() - t0,
            "budget": {"restarts_per_pass": half.max_restarts, "time_cap_per_pass": half.time_cap}}


# -------------------------------------------------------------- coverage audit
COVERAGE_CASES = {
    "distinct": {"theta_gap": 0.20, "mu": (40.0, 25.0, 15.0)},
    # a gap of the order of the estimator's standard error at S = 400
    "near_tied": {"theta_gap": 0.002, "mu": (40.0, 25.0, 15.0)},
    "tied": {"theta_gap": 0.0, "mu": (40.0, 25.0, 15.0)},
}


def _draw(rng, S, mu, cost_a, cost_b, t_mean, shape, shared_n=None, shared_z=None):
    """Scenario aggregates for one arm with known targets (k, S)."""
    k = len(mu)
    n = shared_n if shared_n is not None else rng.poisson(np.asarray(mu)[:, None], size=(k, S)).astype(float)
    z = shared_z if shared_z is not None else rng.normal(size=(k, S))
    cost = np.asarray(cost_a)[:, None] + np.asarray(cost_b)[:, None] * n + 2.0 * z
    tot = rng.gamma(np.maximum(n * shape, 1e-12), (np.asarray(t_mean) / shape)[:, None])
    tot[n == 0] = 0.0
    return {"cost": cost, "n": n, "tot": tot, "wait": 0.5 * tot, "ride": 0.5 * tot,
            "vdelay": 0 * tot}, n, z


def _arm_params(case, arm, H, wr):
    """District parameters whose population scores follow the case's bottleneck gap."""
    mu = np.asarray(COVERAGE_CASES[case]["mu"])
    gap = COVERAGE_CASES[case]["theta_gap"]
    base = 30.0 + 3.0 * arm
    target = np.array([base, base * (1 - gap), base * 0.7])
    t_mean = np.array([0.4, 0.5, 0.6]) + 0.05 * arm
    cost_b = np.array([1.0, 1.2, 1.5])
    cost_a = (target - wr * t_mean) * H - cost_b * mu      # E[cost]/H + wr t = target
    return mu, cost_a, cost_b, t_mean, target


def coverage_case(case: str, S: int = 400, n_data: int = 1000, B: int = 2000, H: float = 6.0,
                  wr: float = 3.0, ell: float = 4.0, fleet=(4, 5, 4, 5), seed: int = 7,
                  shape: float = 2.0, level: float = 0.95) -> Dict:
    rng = np.random.default_rng(seed)
    W = multiplicities(S, B, seed + 1)
    ones = np.ones((1, S), dtype=np.int64)
    params = [_arm_params(case, a, H, wr) for a in range(4)]
    J_true = [ell * fleet[a] + params[a][4].max() for a in range(4)]
    contrast_true = J_true[0] - J_true[1]
    inter_true = J_true[0] + J_true[3] - J_true[1] - J_true[2]
    mean_true = [float((p[0] * p[3]).sum() / p[0].sum()) for p in params]
    hits = {k: 0 for k in ("J_pct", "J_proj", "contrast_pct", "contrast_proj",
                           "inter_pct", "inter_proj", "mean_pct")}
    widths = {k: [] for k in hits}
    for _ in range(n_data):
        arrs = []
        n0 = z0 = None
        for a in range(4):
            mu, ca, cb, tm, _t = params[a]
            arr, n0_, z0_ = _draw(rng, S, mu, ca, cb, tm, shape, shared_n=n0, shared_z=z0)
            if a == 0:
                n0, z0 = n0_, z0_          # matched-arm dependence: same passengers
            arrs.append(arr)
        bs = [boot_arm(arr, fleet[a], ell, wr, H, W) for a, arr in enumerate(arrs)]
        pts = [boot_arm(arr, fleet[a], ell, wr, H, ones) for a, arr in enumerate(arrs)]
        # percentile intervals
        def pct(x, truth, key):
            lo, hi, _ = interval(x, level)
            hits[key] += int(lo <= truth <= hi)
            widths[key].append(hi - lo)
        pct(bs[0]["J_hat"], J_true[0], "J_pct")
        pct(bs[0]["J_hat"] - bs[1]["J_hat"], contrast_true, "contrast_pct")
        pct(bs[0]["J_hat"] + bs[3]["J_hat"] - bs[1]["J_hat"] - bs[2]["J_hat"], inter_true, "inter_pct")
        pct(bs[0]["mean_total_h"], mean_true[0], "mean_pct")
        # projection
        th, tb = [], []
        for arr in arrs:
            th.append(district_theta(arr, ones, H, wr)[0][:, 0])
            tb.append(district_theta(arr, W, H, wr)[0])
        D = np.max(np.vstack([np.abs(b - t[:, None]) for b, t in zip(tb, th)]), axis=0)
        q = float(np.quantile(D, level))
        L = [ell * fleet[a] + (th[a] - q).max() for a in range(4)]
        U = [ell * fleet[a] + (th[a] + q).max() for a in range(4)]
        def proj(lo, hi, truth, key):
            hits[key] += int(lo <= truth <= hi)
            widths[key].append(hi - lo)
        proj(L[0], U[0], J_true[0], "J_proj")
        proj(L[0] - U[1], U[0] - L[1], contrast_true, "contrast_proj")
        proj(L[0] + L[3] - U[1] - U[2], U[0] + U[3] - L[1] - L[2], inter_true, "inter_proj")
    out = {"case": case, "S": S, "n_data": n_data, "B": B, "level": level, "results": {}}
    for k in hits:
        p = hits[k] / n_data
        out["results"][k] = {"coverage": p, "mc_se": math.sqrt(p * (1 - p) / n_data),
                             "mean_width": float(np.mean(widths[k]))}
    return out


def coverage_tail(S: int = 400, n_data: int = 1000, B: int = 2000, seed: int = 11,
                  mu=(40.0, 25.0, 15.0), t_mean=(0.4, 0.5, 0.6), shape: float = 2.0,
                  q: float = 0.95, level: float = 0.95) -> Dict:
    """Pooled 95th-percentile coverage with passenger-level resampling."""
    rng = np.random.default_rng(seed)
    W = multiplicities(S, B, seed + 1)
    mu, t_mean = np.asarray(mu), np.asarray(t_mean)
    w = mu / mu.sum()
    cdf = lambda x: float(np.sum(w * sps.gamma.cdf(x, shape, scale=t_mean / shape)))
    truth = optimize.brentq(lambda x: cdf(x) - q, 1e-6, 20.0)
    hit, widths = 0, []
    for _ in range(n_data):
        n = rng.poisson(mu[:, None], size=(3, S))
        vals, scen = [], []
        for i in range(3):
            tot = int(n[i].sum())
            vals.append(rng.gamma(shape, t_mean[i] / shape, size=tot))
            scen.append(np.repeat(np.arange(S), n[i]))
        v, s = np.concatenate(vals), np.concatenate(scen)
        est = weighted_quantile(v, s, W, q)
        lo, hi, _ = interval(est, level)
        hit += int(lo <= truth <= hi)
        widths.append(hi - lo)
    p = hit / n_data
    return {"case": "pooled_p95", "S": S, "n_data": n_data, "truth": truth,
            "results": {"p95_pct": {"coverage": p, "mc_se": math.sqrt(p * (1 - p) / n_data),
                                    "mean_width": float(np.mean(widths))}}}


# ------------------------------------------------------------- menu audit
FINE_MENU_MIN = tuple(float(x) for x in np.arange(0.5, 360.0001, 0.5))


def continuous_schedule(inst, P, labels):
    """The manuscript's continuous method: per-district Newton minimiser of h_i,
    clipped to the capacity bound, then the smallest fleet (thm:fleet_lb)."""
    from lib.campaign.model import district_moments, h_curve, fleet_curve, lambda_bar
    cs, Vs, hs = [], [], []
    for d in districts(labels):
        mom = district_moments(inst, d)
        res = optimize.minimize_scalar(lambda x: float(h_curve(mom, P, [x])[0]),
                                       bounds=(1e-4, 20.0), method="bounded",
                                       options={"xatol": 1e-9})
        c = float(res.x)
        cap = float(lambda_bar(np.array([float(P.Q)]), P.eps)[0]) / (P.Lambda * mom.mass)
        c = min(c, cap)
        v = float(fleet_curve(mom, P, [c])[0])
        cs.append(c); Vs.append(v); hs.append(float(h_curve(mom, P, [c])[0]))
    feasible = all(np.isfinite(Vs)) and sum(Vs) <= P.fleet_cap
    J = P.ell * sum(Vs) + max(hs) if feasible else float("inf")
    return {"c_min": [60 * c for c in cs], "V": Vs, "J": J, "feasible": feasible}


def menu_audit(inst, P, A_lab, D_lab) -> Dict:
    from dataclasses import replace as _r
    fine = _r(P, menu_min=FINE_MENU_MIN)
    out = {}
    for name, Pm in (("primary", P), ("fine", fine)):
        m = MModel(inst, Pm)
        a = m.schedule(districts(A_lab), "C")
        b = m.schedule(districts(A_lab), "D")
        d = m.schedule(districts(D_lab), "D")
        menu = Pm.menu_min
        out[name] = {}
        for arm, s in (("A", a), ("B", b), ("D", d)):
            cm = [menu[i] for i in s.c_idx] if s.feasible else []
            out[name][arm] = {"J": s.J, "c_min": cm, "V": s.V,
                              "at_boundary": [c in (menu[0], menu[-1]) for c in cm]}
        out[name]["B-D"] = b.J - d.J
        out[name]["A-B"] = a.J - b.J
    out["continuous"] = {"B": continuous_schedule(inst, P, A_lab),
                         "D": continuous_schedule(inst, P, D_lab)}
    out["fine_minus_primary"] = {k: out["fine"][k]["J"] - out["primary"][k]["J"] for k in ("A", "B", "D")}
    return out
