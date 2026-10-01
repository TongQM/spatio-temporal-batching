"""Plan v4 section 8: paired uncertainty for frozen designs and service evidence.

Every replicate resamples whole test scenarios with the SAME multiplicities in
every arm of one regime (paired); different regimes have independent test
demand and get independent multiplicities.  Quantities are rebuilt from pooled
(district x scenario) aggregates:

* provider cost  = ell * fleet + sum_i sum_s cost_is / (S H)   (additive, smooth)
* district mean total time = sum_s tot_is / sum_s n_is            (passenger pooled)
* district exceedance share r_i(tau) = sum_s exc_is / sum_s n_is  (W > tau)

The empirical p95 <= tau screen is exactly r_i(tau) <= 0.05 (inverted CDF), so
formal service inference uses the exceedance share at the fixed threshold.

Bands: the 1 - alpha quantile q of the largest absolute centred deviation over
a declared family of coordinates in common units, point +- q.  Cost families
use 95%; the district-mean and exceedance families use 97.5% each, so a joint
service statement holds at 95% by Bonferroni.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.campaign.stats import multiplicities, verdict

B_DEFAULT = 2000
COST_LEVEL = 0.95
SERVICE_LEVEL = 0.975
EXCEED_CAP = 0.05


def cell_multiplicities(cell_id: str, S: int, B: int = B_DEFAULT) -> np.ndarray:
    seed = int(hashlib.sha256(f"csp-v4-boot|{cell_id}".encode()).hexdigest()[:8], 16)
    return multiplicities(S, B, seed)


def cost_rep(arr: Dict[str, np.ndarray], fleet: int, ell: float, H: float,
             W: Optional[np.ndarray] = None) -> np.ndarray:
    S = arr["cost"].shape[1]
    tot = arr["cost"].sum(axis=0)
    if W is None:
        return np.array([ell * fleet + tot.sum() / (S * H)])
    return ell * fleet + (W @ tot) / (S * H)


def service_rep(arr: Dict[str, np.ndarray], tau_w: float, W: Optional[np.ndarray] = None):
    """District mean total minutes and exceedance shares; (k, B) each, NaN if undefined."""
    if W is None:
        W = np.ones((1, arr["n"].shape[1]))
    n = arr["n"] @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = 60.0 * (arr["tot"] @ W.T) / n
        exc = (arr[f"exc{tau_w:g}"] @ W.T) / n
    mean[n == 0] = np.nan
    exc[n == 0] = np.nan
    return mean, exc


def pointwise(boot: np.ndarray, level: float = COST_LEVEL) -> Tuple[float, float]:
    b = boot[np.isfinite(boot)]
    if b.size < boot.size or b.size == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def max_dev_band(point: np.ndarray, boot: np.ndarray, level: float) -> Dict:
    """point (m,), boot (m, B): simultaneous band point +- q over the m coordinates."""
    point = np.asarray(point, float)
    boot = np.asarray(boot, float)
    if point.size == 0:
        return {"q": float("nan"), "status": "empty family"}
    if not np.isfinite(point).all() or not np.isfinite(boot).all():
        return {"q": float("nan"), "status": "insufficient inference: undefined coordinate or replicate",
                "undefined": int((~np.isfinite(boot)).any(axis=1).sum())}
    D = np.abs(boot - point[:, None]).max(axis=0)
    q = float(np.quantile(D, level))
    degenerate = np.all(boot == point[:, None], axis=1)
    return {"q": q, "status": "ok", "degenerate": degenerate.tolist(),
            "lower": (point - q).tolist(), "upper": (point + q).tolist()}


def zero_count_bound(n_by_scen: np.ndarray, alpha: float) -> float:
    """Upper bound on a district's exceedance share when NO test passenger exceeds.

    The bootstrap is degenerate there, and a zero-width band is not allowed
    (plan 8.2).  With X_s exceedances and n_s users on day s, X_s <= n_s 1{X_s>0},
    so r = E X / E n <= (max_s n_s / mean_s n_s) P(X_s > 0), and 0 of S days
    with an exceedance bounds P(X_s > 0) by 1 - alpha^(1/S) (exact binomial).
    The day-size ratio is the observed one: a declared convention.
    """
    n = np.asarray(n_by_scen, float)
    S = int((n > 0).sum())
    if S == 0:
        return float("nan")
    ratio = float(n.max() / n[n > 0].mean())
    return float(min(1.0, ratio * (1.0 - alpha ** (1.0 / S))))


def _g(r):
    return np.arcsin(np.sqrt(np.clip(r, 0.0, 1.0)))


def _ginv(x):
    return np.sin(np.clip(x, 0.0, np.pi / 2)) ** 2


def exceed_band(points: np.ndarray, boots: np.ndarray, n_rows: Sequence[np.ndarray],
                level: float) -> Dict:
    """Simultaneous bounds for district exceedance shares (amendment 1).

    The max-absolute-deviation band is built on the arcsine-square-root scale,
    where a proportion's sampling variance hardly depends on its level: on the
    raw scale a low observed count gives a narrow bootstrap band and an upper
    bound that is too low (coverage audit, rare-event case).  Districts with no
    exceedance in any replicate get the exact day-level zero-count bound.  ONE
    error budget 1 - level covers the family: half to the band and half split
    over the zero-count districts when both kinds occur.
    """
    points = np.asarray(points, float)
    boots = np.asarray(boots, float)
    m = points.size
    if m == 0:
        return {"status": "empty family"}
    if not np.isfinite(points).all() or not np.isfinite(boots).all():
        return {"status": "insufficient inference: undefined coordinate or replicate"}
    deg = np.all(boots == points[:, None], axis=1)
    zero = deg & (points == 0)
    if (deg & ~zero).any():
        return {"status": "insufficient inference: degenerate nonzero coordinate"}
    alpha = 1.0 - level
    nz = ~zero
    n_zero, n_nz = int(zero.sum()), int(nz.sum())
    a_band = alpha / 2 if (n_zero and n_nz) else (alpha if n_nz else 0.0)
    a_zero = (alpha / 2 if n_nz else alpha) / max(n_zero, 1)
    lower = np.zeros(m)
    upper = np.zeros(m)
    q = float("nan")
    if n_nz:
        G = _g(points[nz])
        D = np.abs(_g(boots[nz]) - G[:, None]).max(axis=0)
        q = float(np.quantile(D, 1.0 - a_band))
        lower[nz] = _ginv(G - q)
        upper[nz] = _ginv(G + q)
    for i in np.nonzero(zero)[0]:
        upper[i] = zero_count_bound(n_rows[i], a_zero)
    note = "ok" if not n_zero else "ok; zero-count bound for districts with no exceedance"
    return {"status": note, "q_arcsine": q, "lower": lower, "upper": upper,
            "alpha_band": a_band, "alpha_zero_each": a_zero if n_zero else None}


def service_label(mean_pt, exc_pt, mean_hi, exc_hi, tau_t, n_min) -> str:
    """Plan 8.2 labels for one design at its requested limits."""
    if n_min == 0 or not (np.isfinite(mean_pt).all() and np.isfinite(exc_pt).all()):
        return "insufficient service evidence"
    if (mean_pt > tau_t + 1e-9).any() or (exc_pt > EXCEED_CAP + 1e-12).any():
        return "observed violation"
    if mean_hi is None or exc_hi is None or not (np.isfinite(mean_hi).all() and np.isfinite(exc_hi).all()):
        return "observed pass, uncertainty unresolved (insufficient inference)"
    if (mean_hi <= tau_t + 1e-9).all() and (exc_hi <= EXCEED_CAP + 1e-12).all():
        return "supported at the declared simultaneous level"
    return "observed pass, uncertainty unresolved"


def design_service(arr, tau_t: float, tau_w: float, W: np.ndarray,
                   level: float = SERVICE_LEVEL) -> Dict:
    """Per-design family: simultaneous over the design's own districts."""
    fam = family_service([("design", arr, tau_t, tau_w, W)], level)
    m_pt, e_pt = service_rep(arr, tau_w)
    return {"mean_min": m_pt[:, 0].tolist(), "exceed": e_pt[:, 0].tolist(),
            "mean_band_q": fam["mean_band_q"], "exceed_band_q_arcsine": fam["exceed_band_q_arcsine"],
            "mean_band_status": fam["mean_status"], "exceed_band_status": fam["exceed_status"],
            "mean_upper": fam["upper"]["design"]["mean"], "exceed_upper": fam["upper"]["design"]["exceed"],
            "label": fam["labels"]["design"]}


def family_service(members: Sequence[Tuple[str, Dict, float, float, np.ndarray]],
                   level: float = SERVICE_LEVEL) -> Dict:
    """Family-wide bands: members are (name, arr, tau_t, tau_w, W of its cell)."""
    m_pts, m_bs, e_pts, e_bs, idx, n_rows = [], [], [], [], [], []
    for name, arr, tau_t, tau_w, W in members:
        mp, ep = service_rep(arr, tau_w)
        mb, eb = service_rep(arr, tau_w, W)
        m_pts.append(mp[:, 0]); e_pts.append(ep[:, 0]); m_bs.append(mb); e_bs.append(eb)
        idx.append((name, mp.shape[0], tau_t))
        n_rows += [arr["n"][i] for i in range(arr["n"].shape[0])]
    mp, ep = np.concatenate(m_pts), np.concatenate(e_pts)
    bm = max_dev_band(mp, np.vstack(m_bs), level)
    be = exceed_band(ep, np.vstack(e_bs), n_rows, level)
    mean_status = bm["status"]
    if mean_status == "ok" and any(bm["degenerate"]):
        mean_status = "insufficient inference: degenerate district mean"
    hi_m_all = np.asarray(bm["upper"]) if mean_status == "ok" else None
    lo_m_all = np.asarray(bm["lower"]) if mean_status == "ok" else None
    exc_ok = be["status"].startswith("ok")
    hi_e_all = be["upper"] if exc_ok else None
    lo_e_all = be["lower"] if exc_ok else None
    out, bounds, pos = {}, {}, 0
    for (name, k, tau_t), (_, arr, _, _, _) in zip(idx, members):
        sl = slice(pos, pos + k)
        pos += k
        hi_m = None if hi_m_all is None else hi_m_all[sl]
        hi_e = None if hi_e_all is None else hi_e_all[sl]
        n_min = int(arr["n"].sum(axis=1).min())
        out[name] = service_label(mp[sl], ep[sl], hi_m, hi_e, tau_t, n_min)
        bounds[name] = {"mean_lower": None if lo_m_all is None else lo_m_all[sl].tolist(),
                        "mean": None if hi_m is None else hi_m.tolist(),
                        "exceed_lower": None if lo_e_all is None else lo_e_all[sl].tolist(),
                        "exceed": None if hi_e is None else hi_e.tolist()}
    return {"mean_band_q": bm["q"], "exceed_band_q_arcsine": be.get("q_arcsine"),
            "mean_status": mean_status, "exceed_status": be["status"], "labels": out,
            "upper": bounds, "level_each": level}


def contrast(arms: Dict[str, Tuple[Dict, int]], coef: Dict[str, float], ell: float, H: float,
             W: np.ndarray, ref: Optional[str] = None) -> Dict:
    """Signed provider-cost contrast sum_a coef_a * cost_a, point and replicates."""
    pt = sum(c * cost_rep(arms[a][0], arms[a][1], ell, H)[0] for a, c in coef.items())
    bt = sum(c * cost_rep(arms[a][0], arms[a][1], ell, H, W) for a, c in coef.items())
    out = {"point": float(pt), "boot": bt}
    if ref is not None:
        rp = cost_rep(arms[ref][0], arms[ref][1], ell, H)[0]
        rb = cost_rep(arms[ref][0], arms[ref][1], ell, H, W)
        out["pct_point"] = float(100.0 * pt / rp)
        out["pct_boot"] = 100.0 * bt / rb
    return out


def judge(point: float, lo: float, hi: float, margin: float) -> str:
    try:
        return verdict(lo, hi, margin)
    except ValueError:
        return "undefined"


# ---------------------------------------------------------------------------
# coverage audit with known targets (plan 8.2)
# ---------------------------------------------------------------------------

def _grid_sampler(inst, Lambda, H, S, rng):
    """Vectorised draw with the campaign sampler's distribution on square blocks:
    Poisson counts, blocks by mass, uniform points in the block, uniform times."""
    from lib.campaign.scenarios import ScenarioSet
    ns = rng.poisson(Lambda * H, size=S)
    N = int(ns.sum())
    blk = rng.choice(inst.n, size=N, p=inst.prob)
    half = np.sqrt(inst.area_km2[blk]) / 2.0
    xy = inst.pos_km[blk] + rng.uniform(-1, 1, size=(N, 2)) * half[:, None]
    t = rng.uniform(0.0, H, size=N)
    scen = np.repeat(np.arange(S), ns)
    order = np.lexsort((t, scen))
    offs = np.concatenate([[0], np.cumsum(ns)]).astype(np.int64)
    pid = np.concatenate([np.arange(n) for n in ns]) if N else np.zeros(0, np.int64)
    return ScenarioSet("csp-v4-inference", 0, float(Lambda), float(H), S, t[order], xy[order, 0],
                       xy[order, 1], blk[order].astype(np.int64), scen, pid.astype(np.int64),
                       offs, "audit")


def _arrays(inst, sset, design, P):
    from lib.campaign.csp import csp_arrays
    from lib.campaign.evaluate import evaluate_locked
    return csp_arrays(evaluate_locked(inst, sset, design, P))


COVERAGE_CASES = ("near_boundary", "sparse_unequal", "paired_contrast", "tied_bottleneck",
                  "mean_near_limit", "small_exceedance")


def _case_designs(case):
    from lib.campaign.evaluate import LockedDesign
    from lib.campaign.instance import synthetic_grid
    if case == "near_boundary":
        return synthetic_grid(3, "uniform"), 50.0, {"D": LockedDesign(
            "D", "t", "D", (0, 0, 1, 0, 0, 1, 0, 0, 1), [10.5 / 60, 10.5 / 60], [3, 2])}, 20.0, 10.0
    if case == "sparse_unequal":
        return synthetic_grid(3, "far"), 25.0, {"D": LockedDesign(
            "D", "t", "D", (0, 1, 1, 1, 1, 1, 1, 1, 1), [9.0 / 60, 8.0 / 60], [2, 4])}, 20.0, 10.0
    if case == "paired_contrast":
        lab = (0, 0, 1, 0, 0, 1, 2, 2, 2)
        return synthetic_grid(3, "near"), 50.0, {
            "A": LockedDesign("A", "t", "C", lab, [8 / 60] * 3, [2, 2, 2]),
            "B": LockedDesign("B", "t", "D", lab, [7 / 60, 9 / 60, 8 / 60], [2, 2, 2]),
            "D": LockedDesign("D", "t", "D", (0, 0, 0, 0, 0, 1, 2, 2, 1),
                              [7 / 60, 9 / 60, 8 / 60], [3, 2, 2])}, 20.0, 10.0
    if case == "tied_bottleneck":
        return synthetic_grid(3, "uniform", "center"), 60.0, {"D": LockedDesign(
            "D", "t", "D", (0, 1, 2, 0, 1, 2, 0, 1, 2), [10.4 / 60, 8.0 / 60, 10.4 / 60],
            [2, 2, 2])}, 20.0, 10.0
    if case == "mean_near_limit":
        # tau_T is set from the truth below: 0.02 min under the largest district mean
        return synthetic_grid(3, "far"), 50.0, {"D": LockedDesign(
            "D", "t", "D", (0, 0, 1, 0, 0, 1, 0, 0, 1), [12.0 / 60, 14.0 / 60], [3, 3])}, None, 15.0
    if case == "small_exceedance":
        # one-block district whose true exceedance at 10 minutes is about 0.0003
        return synthetic_grid(3, "uniform"), 25.0, {"D": LockedDesign(
            "D", "t", "D", (0, 1, 1, 1, 1, 1, 1, 1, 1), [10.003 / 60, 8.0 / 60], [2, 4])}, 20.0, 10.0
    raise ValueError(case)


def coverage_case(case: str, n_data: int = 1000, S: int = 400, B: int = B_DEFAULT,
                  n_truth: int = 60000, seed: int = 20260930) -> Dict:
    """Coverage, width and label errors of the implemented procedure against known
    targets (ratio-of-expectation limits from a large independent draw)."""
    from lib.campaign.model import Params
    H = 6.0
    inst, L, designs, tau_t, tau_w = _case_designs(case)
    P = Params(L, 1.0)
    rng = np.random.default_rng([seed, COVERAGE_CASES.index(case)])
    agg = {n: None for n in designs}
    chunk = 400
    for _ in range(n_truth // chunk):
        ss = _grid_sampler(inst, L, H, chunk, rng)
        for n, d in designs.items():
            a = _arrays(inst, ss, d, P)
            sm = {k: v.sum(axis=1) for k, v in a.items()}
            agg[n] = sm if agg[n] is None else {k: agg[n][k] + sm[k] for k in sm}
    truth = {n: {"cost": P.ell * designs[n].fleet + sm["cost"].sum() / (n_truth * H),
                 "mean": 60.0 * sm["tot"] / sm["n"], "exceed": sm[f"exc{tau_w:g}"] / sm["n"]}
             for n, sm in agg.items()}
    tm = np.concatenate([truth[n]["mean"] for n in designs])
    te = np.concatenate([truth[n]["exceed"] for n in designs])
    if tau_t is None:
        tau_t = float(tm.max()) - 0.02          # the truth violates the mean limit by 0.02 min
    tau_pass = float(tm.max()) + 0.3            # and passes this one
    viol = {n: bool((truth[n]["mean"] > tau_t + 1e-9).any() or (truth[n]["exceed"] > EXCEED_CAP).any())
            for n in designs}
    keys = ("point_mean", "point_exc", "band_mean", "band_exc", "joint", "upper_mean", "upper_exc",
            "upper_joint", "q_mean", "q_exc", "c_point", "c_band", "c_q", "zero_datasets")
    res = {k: [] for k in keys}
    res["supported"], res["supported_pass"], res["insufficient"] = [], [], 0
    for i in range(n_data):
        ss = _grid_sampler(inst, L, H, S, rng)
        W = multiplicities(S, B, seed + 1 + i)
        arrs = {n: _arrays(inst, ss, d, P) for n, d in designs.items()}
        fam = family_service([(n, arrs[n], tau_t, tau_w, W) for n in designs])
        if fam["mean_status"] != "ok" or not fam["exceed_status"].startswith("ok"):
            res["insufficient"] += 1
            continue
        mp = np.concatenate([service_rep(arrs[n], tau_w)[0][:, 0] for n in designs])
        ep = np.concatenate([service_rep(arrs[n], tau_w)[1][:, 0] for n in designs])
        mb = np.vstack([service_rep(arrs[n], tau_w, W)[0] for n in designs])
        eb = np.vstack([service_rep(arrs[n], tau_w, W)[1] for n in designs])
        lo_m, hi_m = np.quantile(mb, .025, axis=1), np.quantile(mb, .975, axis=1)
        lo_e, hi_e = np.quantile(eb, .025, axis=1), np.quantile(eb, .975, axis=1)
        res["point_mean"].append(np.mean((lo_m <= tm) & (tm <= hi_m)))
        res["point_exc"].append(np.mean((lo_e <= te) & (te <= hi_e)))
        mu = np.concatenate([fam["upper"][n]["mean"] for n in designs])
        ml = np.concatenate([fam["upper"][n]["mean_lower"] for n in designs])
        eu = np.concatenate([fam["upper"][n]["exceed"] for n in designs])
        el = np.concatenate([fam["upper"][n]["exceed_lower"] for n in designs])
        cm = bool(np.all((ml <= tm + 1e-12) & (tm <= mu + 1e-12)))
        ce = bool(np.all((el <= te + 1e-15) & (te <= eu + 1e-15)))
        res["band_mean"].append(cm)
        res["band_exc"].append(ce)
        res["joint"].append(cm and ce)
        um, ue = bool(np.all(tm <= mu + 1e-12)), bool(np.all(te <= eu + 1e-15))
        res["upper_mean"].append(um)
        res["upper_exc"].append(ue)
        res["upper_joint"].append(um and ue)
        res["q_mean"].append(fam["mean_band_q"])
        res["q_exc"].append(fam["exceed_band_q_arcsine"])
        res["zero_datasets"].append(bool(np.any(ep == 0) and np.any(te > 0)))
        res["supported"].append({n: fam["labels"][n].startswith("supported") for n in designs})
        fam2 = family_service([(n, arrs[n], tau_pass, tau_w, W) for n in designs])
        res["supported_pass"].append({n: fam2["labels"][n].startswith("supported") for n in designs})
        if case == "paired_contrast":
            arms = {n: (arrs[n], designs[n].fleet) for n in designs}
            cs = [contrast(arms, {"A": 1, "B": -1}, P.ell, H, W),
                  contrast(arms, {"B": 1, "D": -1}, P.ell, H, W)]
            tv = [truth["A"]["cost"] - truth["B"]["cost"], truth["B"]["cost"] - truth["D"]["cost"]]
            pts = np.array([c["point"] for c in cs])
            band = max_dev_band(pts, np.vstack([c["boot"] for c in cs]), COST_LEVEL)
            res["c_point"].append(np.mean([pointwise(c["boot"])[0] <= t <= pointwise(c["boot"])[1]
                                           for c, t in zip(cs, tv)]))
            res["c_band"].append(bool(np.all(np.abs(pts - np.array(tv)) <= band["q"])))
            res["c_q"].append(band["q"])

    def rate(x):
        x = np.asarray(x, float)
        p = float(x.mean()) if x.size else float("nan")
        return {"rate": p, "mc_se": float(np.sqrt(p * (1 - p) / max(x.size, 1))) if x.size else None,
                "n": int(x.size)}
    out = {"case": case, "n_data": n_data, "n_defined": len(res["joint"]), "S": S, "B": B,
           "n_truth": n_truth, "limits": [tau_t, tau_w], "passing_mean_limit": tau_pass,
           "truth": {n: {"cost": float(t["cost"]), "mean_min": t["mean"].tolist(),
                         "exceed": t["exceed"].tolist(), "violates": viol[n]} for n, t in truth.items()},
           "coverage": {"pointwise_mean_95": rate(res["point_mean"]),
                        "pointwise_exceed_95": rate(res["point_exc"]),
                        "band_mean_97.5": rate(res["band_mean"]),
                        "band_exceed_97.5": rate(res["band_exc"]),
                        "joint_service_95": rate(res["joint"]),
                        "upper_mean_97.5": rate(res["upper_mean"]),
                        "upper_exceed_97.5": rate(res["upper_exc"]),
                        "upper_joint_95": rate(res["upper_joint"])},
           "width": {"mean_q_min": float(np.mean(res["q_mean"])) if res["q_mean"] else None,
                     "exceed_q_arcsine": float(np.nanmean(np.asarray(res["q_exc"], float)))
                     if res["q_exc"] else None},
           "datasets_with_zero_count_district": rate(res["zero_datasets"]),
           "supported_rate": {n: dict(rate([x[n] for x in res["supported"]]), truth_violates=viol[n])
                              for n in designs},
           "supported_rate_at_passing_mean_limit": {n: rate([x[n] for x in res["supported_pass"]])
                                                    for n in designs},
           "insufficient": res["insufficient"]}
    if case == "paired_contrast":
        out["coverage"]["contrast_pointwise_95"] = rate(res["c_point"])
        out["coverage"]["contrast_band_95"] = rate(res["c_band"])
        out["width"]["contrast_q"] = float(np.mean(res["c_q"]))
    return out
