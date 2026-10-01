"""Paired scenario bootstrap, projection bands, and practical-margin verdicts.

Every replicate resamples whole test scenarios with the SAME multiplicities in
every arm (plan section 5).  District nonfleet cost rates and passenger-weighted
district times are rebuilt from pooled scenario aggregates before the district
maximum is taken; averaging per-scenario maxima would estimate something else.

Two interval constructions:

* ``boot_*`` percentile intervals: diagnostics only for maxima and interactions
  (nonsmooth at tied bottlenecks; Fang and Santos 2019).
* ``projection``: the conservative simultaneous construction of the plan's
  inference gate.  Bootstrap the smooth vector theta_ai = c_ai + w t_ai, take
  the 95th percentile q of the largest absolute centred deviation over the
  declared family, and project [theta - q, theta + q] through the maximum.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

B_DEFAULT = 2000
BOOT_SEED = 20260929


def multiplicities(S: int, B: int = B_DEFAULT, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(B, S))
    W = np.zeros((B, S), dtype=np.int64)
    np.add.at(W, (np.repeat(np.arange(B), S), idx.ravel()), 1)
    return W


def district_theta(arr: Dict[str, np.ndarray], W: np.ndarray, H: float, wr: float):
    """theta (k, B) and an undefined-mask, from (k, S) aggregates and (B, S) weights."""
    S = arr["cost"].shape[1]
    rate = arr["cost"] @ W.T / (S * H)
    n = arr["n"] @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (arr["tot"] @ W.T) / n
    return rate + wr * t, (n == 0)


def boot_arm(arr: Dict[str, np.ndarray], fleet: int, ell: float, wr: float,
             H: float, W: np.ndarray) -> Dict[str, np.ndarray]:
    S = arr["cost"].shape[1]
    theta, undef = district_theta(arr, W, H, wr)
    J = ell * fleet + theta.max(axis=0)
    J[undef.any(axis=0)] = np.nan
    n_all = arr["n"].sum(axis=0) @ W.T
    tot_all = arr["tot"].sum(axis=0) @ W.T
    cost_all = arr["cost"].sum(axis=0) @ W.T / (S * H)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_t = tot_all / n_all
    return {"J_hat": J,
            "S_sys": ell * fleet + cost_all + wr * tot_all / (S * H),
            "provider_total_rate": ell * fleet + cost_all,
            "mean_total_h": mean_t,
            "mean_wait_h": (arr["wait"].sum(axis=0) @ W.T) / n_all}


def point_arm(arr, fleet, ell, wr, H) -> Dict[str, float]:
    W = np.ones((1, arr["cost"].shape[1]), dtype=np.int64)
    return {k: float(v[0]) for k, v in boot_arm(arr, fleet, ell, wr, H, W).items()}


def weighted_quantile(values: np.ndarray, scen: np.ndarray, W: np.ndarray, q: float,
                      chunk: int = 32):
    """Inverted-CDF quantile of passengers with scenario multiplicities; (B,) result.

    Replicates are processed in chunks so memory stays at chunk x N rather than
    B x N (the dense form needed ~8 GB at 400 test scenarios).  Uses the same
    estimator as the point metrics (numpy's "inverted_cdf").
    """
    B = W.shape[0]
    out = np.full(B, np.nan)
    if values.size == 0:
        return out
    o = np.argsort(values, kind="stable")
    v, s = values[o], scen[o]
    for b0 in range(0, B, chunk):
        w = W[b0:b0 + chunk, s].astype(float)       # (chunk, N)
        cw = np.cumsum(w, axis=1)
        tot = cw[:, -1:]
        pos = (cw < q * tot).sum(axis=1)
        pos = np.minimum(pos, v.size - 1)
        blk = v[pos]
        blk[tot[:, 0] == 0] = np.nan
        out[b0:b0 + chunk] = blk
    return out


def interval(x: np.ndarray, level: float = 0.95) -> Tuple[float, float, int]:
    ok = np.isfinite(x)
    if not ok.all():
        return float("nan"), float("nan"), int((~ok).sum())
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a)), 0


def projection(arms: Dict[str, Dict], W: np.ndarray, H: float, wr: float, ell: float,
               level: float = 0.95) -> Dict:
    """Simultaneous bands for every district score of every arm in the family.

    arms[name] = {"arr": (k,S) aggregates, "fleet": int}.  Returns point theta,
    q, and [L_a, U_a] for each arm's J_hat.
    """
    thetas, boots = {}, {}
    ones = np.ones((1, W.shape[1]), dtype=np.int64)
    dev = []
    undefined = 0
    for a, spec in arms.items():
        th, _ = district_theta(spec["arr"], ones, H, wr)
        tb, und = district_theta(spec["arr"], W, H, wr)
        undefined += int(und.any(axis=0).sum())
        thetas[a] = th[:, 0]
        boots[a] = tb
        dev.append(np.abs(tb - th))
    D = np.max(np.vstack(dev), axis=0)
    # An undefined district mean in any replicate makes the band unavailable
    # (plan section 5): report it rather than dropping the coordinate.
    q = float(np.quantile(D, level)) if undefined == 0 and np.isfinite(D).all() else float("nan")
    out = {"q": q, "undefined_replicates": undefined, "arms": {}}
    for a, spec in arms.items():
        F = ell * spec["fleet"]
        th = thetas[a]
        out["arms"][a] = {"J": float(F + th.max()), "L": float(F + (th - q).max()),
                          "U": float(F + (th + q).max())}
    return out


def project_contrast(proj: Dict, coef: Dict[str, float]) -> Tuple[float, float, float]:
    point = sum(c * proj["arms"][a]["J"] for a, c in coef.items())
    lo = sum(c * (proj["arms"][a]["L"] if c > 0 else proj["arms"][a]["U"]) for a, c in coef.items())
    hi = sum(c * (proj["arms"][a]["U"] if c > 0 else proj["arms"][a]["L"]) for a, c in coef.items())
    return float(point), float(lo), float(hi)


def verdict(lo: float, hi: float, delta: float) -> str:
    """Gain interval vs practical margin delta (plan section 5)."""
    if delta is None or not np.isfinite(delta):
        return "undefined"
    if delta <= 0:
        raise ValueError(f"a practical margin must be positive, got {delta}")
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "undefined"
    if lo > delta:
        return "meaningful improvement"
    if hi < -delta:
        return "meaningful deterioration"
    if lo >= -delta and hi <= delta:
        return "practically equivalent"
    return "inconclusive"
