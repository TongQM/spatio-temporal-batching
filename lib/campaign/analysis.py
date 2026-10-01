"""Contrasts for the three research points (plan sections 3 and 5).

Everything is computed from LOCKED designs: selection used design and
validation scenarios only, and here only test outcomes are read.  Paired
bootstrap replicates share scenario multiplicities across every arm evaluated
on the same test set (keyed by the set's digest).

Conventions
-----------
* Gains are "restricted minus richer" (A-B, B-D, U_Q-O_Q ...): positive means
  the richer design is cheaper.
* Practical margins are converted to absolute units from DESIGN-set values of
  the reference arm (A for B-D and A-B, R_C for I_diff, U_Q for I_rule).
* Percentile intervals are diagnostics; formal statements about maxima and
  interactions use ``projection_family`` (plan's inference gate).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from lib.campaign.stats import boot_arm, district_theta, interval, multiplicities, verdict

B_BOOT = 2000
MARGIN_FRAC = 0.02
MARGIN_ABS = {"mean_total_h": 1.0 / 60.0, "p95_total_h": 5.0 / 60.0, "fleet": 1.0}
METRICS = ("J_hat", "S_sys", "provider_total_rate", "mean_total_h")
AUDIT = [("grid5_uniform_depot-sw", 100.0, 1.0, 4), ("grid5_uniform_depot-sw", 100.0, 10.0, 4),
         ("grid5_far_depot-sw", 100.0, 1.0, 4), ("grid5_far_depot-sw", 100.0, 10.0, 4),
         ("pittsburgh25", 25.0, 3.0, 3), ("pittsburgh25", 100.0, 3.0, 3)]


def _load(p):
    with open(p) as fh:
        return json.load(fh)


def blocks_moved(a: Sequence[int], b: Sequence[int]) -> int:
    """Blocks whose district changes, after the best relabelling of b onto a."""
    a, b = np.asarray(a), np.asarray(b)
    ka, kb = a.max() + 1, b.max() + 1
    M = np.zeros((ka, kb))
    np.add.at(M, (a, b), 1)
    r, c = linear_sum_assignment(-M)
    return int(a.size - M[r, c].sum())


class Campaign:
    def __init__(self, root: str, B: int = B_BOOT):
        self.root = root
        self.B = B
        self.cells: Dict[str, Dict] = {}
        for p in glob.glob(os.path.join(root, "cells", "*", "cell.json")):
            c = _load(p)
            self.cells[c["cell_id"]] = c
        self._arr, self._W, self._boot, self._design = {}, {}, {}, {}

    # ------------------------------------------------------------------
    def find(self, inst: str, L: float, wr: float, k: int) -> Optional[Dict]:
        return self.cells.get(f"{inst}__L{L:g}__wr{wr:g}__k{k}")

    def groups(self):
        """(instance, Lambda, wr) -> {k: cell}."""
        out = {}
        for c in self.cells.values():
            out.setdefault((c["instance"]["name"], c["Lambda"], c["wr"]), {})[c["k"]] = c
        return out

    def _dir(self, cell, arm):
        hits = glob.glob(os.path.join(self.root, "cells", cell["cell_id"], "*", "locked", arm))
        return hits[0] if hits else None

    def has(self, cell, arm) -> bool:
        return cell is not None and arm in cell.get("test", {})

    def design(self, cell, arm) -> Dict:
        key = (cell["cell_id"], arm)
        if key not in self._design:
            self._design[key] = _load(os.path.join(self._dir(cell, arm), "design.json"))
        return self._design[key]

    def metrics(self, cell, arm) -> Dict:
        return _load(os.path.join(self._dir(cell, arm), "test_metrics.json"))

    def arrays(self, cell, arm):
        key = (cell["cell_id"], arm)
        if key not in self._arr:
            z = np.load(os.path.join(self._dir(cell, arm), "scenario_metrics.npz"))
            self._arr[key] = {k: z[k] for k in z.files}
        return self._arr[key]

    def W(self, cell) -> np.ndarray:
        dig = cell["scenario_sets"]["test"]["digest"]
        if dig not in self._W:
            S = cell["scenario_sets"]["test"]["n_scen"]
            seed = int(hashlib.sha256(("boot|" + dig).encode()).hexdigest()[:8], 16)
            self._W[dig] = multiplicities(S, self.B, seed)
        return self._W[dig]

    def boot(self, cell, arm) -> Dict[str, np.ndarray]:
        key = (cell["cell_id"], arm)
        if key not in self._boot:
            d = self.design(cell, arm)
            P = cell["params"]
            self._boot[key] = boot_arm(self.arrays(cell, arm), d["fleet"], P["ell"], cell["wr"],
                                       cell["config"]["horizon_h"], self.W(cell))
        return self._boot[key]

    # ------------------------------------------------------------------
    def contrast(self, terms: List[Tuple[float, Dict, str]], metric: str) -> Dict:
        """Signed combination of arms; all terms must share one test set."""
        digs = {c["scenario_sets"]["test"]["digest"] for _, c, _ in terms}
        if len(digs) != 1:
            raise ValueError("a paired contrast needs one common test set")
        point = sum(w * self.metrics(c, a)[metric] for w, c, a in terms)
        bs = sum(w * self.boot(c, a)[metric] for w, c, a in terms)
        lo, hi, n_undef = interval(bs)
        return {"point": float(point), "lo": lo, "hi": hi, "undefined": n_undef,
                "se": float(np.nanstd(bs, ddof=1))}

    def design_ref(self, cell, arm, metric) -> Optional[float]:
        v = cell.get("design_set_scores", {}).get(arm, {}).get(metric)
        return None if v is None or not np.isfinite(v) else float(v)

    def margin(self, cell, ref_arm, metric) -> Optional[float]:
        if metric in MARGIN_ABS:
            return MARGIN_ABS[metric]
        v = self.design_ref(cell, ref_arm, metric)
        return None if v is None else MARGIN_FRAC * abs(v)

    def judged(self, terms, metric, cell, ref_arm) -> Dict:
        r = self.contrast(terms, metric)
        d = self.margin(cell, ref_arm, metric)
        r["delta"] = d
        r["verdict"] = verdict(r["lo"], r["hi"], d) if d is not None else "undefined"
        ref = self.metrics(cell, ref_arm)[metric]
        r["ref"] = float(ref)
        r["rel"] = r["point"] / ref if ref else float("nan")
        return r

    # ------------------------------------------------------------------
    def point1(self) -> List[Dict]:
        rows = []
        for c in sorted(self.cells.values(), key=lambda c: c["cell_id"]):
            M = c.get("M") or {}
            if c["k"] < 2 or not M.get("A") or not M.get("D") or not M.get("B"):
                continue
            A, B, D = M["A"]["J"], M["B"]["J"], M["D"]["J"]
            row = {"cell": c["cell_id"], "instance": c["instance"]["name"], "Lambda": c["Lambda"],
                   "wr": c["wr"], "k": c["k"],
                   "M": {"A": A, "B": B, "D": D, "A-B": A - B, "B-D": B - D,
                         "A-B_rel": (A - B) / A, "B-D_rel": (B - D) / A,
                         "search_error_flag": (M.get("E_of_D") or {}).get("search_error_flag"),
                         "exact": M.get("exact")},
                   "per_seed_B-D": {}, "partition": {}}
            for s, rA in (M["A"].get("per_seed") or {}).items():
                rD = (M["D"].get("per_seed") or {}).get(s)
                Bs = (M.get("B_per_seed") or {}).get(s)
                if rA and rD and Bs is not None:
                    row["per_seed_B-D"][s] = Bs - rD["J"]
            row["partition"] = {"D_differs_from_A": M["A"]["labels"] != M["D"]["labels"],
                                "blocks_moved": blocks_moved(M["A"]["labels"], M["D"]["labels"])}
            for arm in ("B", "D"):
                if self.has(c, arm):
                    cm = [x for x in self.design(c, arm)["c_h"]]
                    row["partition"][f"{arm}_headways_min"] = [round(x * 60) for x in cm]
                    row["partition"][f"{arm}_fleet"] = self.design(c, arm)["V"]
            ops = {}
            for suffix in ("", "+cal"):
                if all(self.has(c, a + suffix) for a in ("A", "B", "D")):
                    for m in METRICS:
                        ops[f"A-B{suffix}|{m}"] = self.judged([(1, c, "A" + suffix), (-1, c, "B" + suffix)], m, c, "A" + suffix)
                        ops[f"B-D{suffix}|{m}"] = self.judged([(1, c, "B" + suffix), (-1, c, "D" + suffix)], m, c, "A" + suffix)
            row["operational"] = ops
            rows.append(row)
        return rows

    def point2a(self) -> List[Dict]:
        rows = []
        for c in sorted(self.cells.values(), key=lambda c: c["cell_id"]):
            M = c.get("M") or {}
            if c["k"] < 2:
                continue
            row = {"cell": c["cell_id"], "instance": c["instance"]["name"], "Lambda": c["Lambda"],
                   "wr": c["wr"], "k": c["k"]}
            if M.get("A") and M.get("D") and (M.get("RC_M") or {}).get("J") is not None \
                    and (M.get("RD_M") or {}).get("J") is not None:
                A, D, RC, RD = M["A"]["J"], M["D"]["J"], M["RC_M"]["J"], M["RD_M"]["J"]
                m = {"I_diff": A + RD - RC - D, "Delta_S": RC - A, "Delta_T": RC - RD,
                     "Delta_J": RC - D, "R_C": RC}
                m["I_diff_rel"] = m["I_diff"] / RC
                for a in (30, 120):
                    rc, rd = M.get(f"RC_M@a{a}", {}).get("J"), M.get(f"RD_M@a{a}", {}).get("J")
                    if rc is not None and rd is not None:
                        m[f"I_diff@a{a}"] = A + rd - rc - D
                        m[f"I_diff_rel@a{a}"] = (A + rd - rc - D) / rc
                m["reference_equals_A"] = abs(RC - A) < 1e-9
                m["reference_equals_D"] = abs(RD - D) < 1e-9
                row["M"] = m
            for track, arms, metric in (("E", ("OC_E", "RD_E", "RC_E", "OD_E"), "J_hat"),
                                        ("S", ("OC_S", "RD_S", "RC_S", "OD_S"), "S_sys"),
                                        ("M_ops", ("A", "RD_M", "RC_M", "D"), "J_hat"),
                                        ("M_ops_cal", ("A+cal", "RD_M+cal", "RC_M+cal", "D+cal"), "J_hat")):
                if all(self.has(c, a) for a in arms):
                    oc, rd, rc, od = arms
                    terms = [(1, c, oc), (1, c, rd), (-1, c, rc), (-1, c, od)]
                    res = {"I_diff": self.judged(terms, metric, c, rc),
                           "Delta_S": self.contrast([(1, c, rc), (-1, c, oc)], metric),
                           "Delta_T": self.contrast([(1, c, rc), (-1, c, rd)], metric),
                           "Delta_J": self.contrast([(1, c, rc), (-1, c, od)], metric)}
                    other = "S_sys" if metric == "J_hat" else "J_hat"
                    res[f"I_diff|{other}"] = self.judged(terms, other, c, rc)
                    res["I_diff|mean_total_h"] = self.contrast(terms, "mean_total_h")
                    res["I_diff|provider_total_rate"] = self.contrast(terms, "provider_total_rate")
                    row[track] = res
            rows.append(row)
        return rows

    def _best_over_k(self, cells_by_k, Kset, arm_k1, arm_k, score_key):
        cands = []
        for k in Kset:
            c = cells_by_k.get(k)
            if c is None:
                return None
            arm = arm_k1 if k == 1 else arm_k
            track = "S" if score_key == "S" else "E"
            info = (c.get(track) or {}).get(arm) or {}
            if "val_J_hat" not in info or not self.has(c, arm):
                continue
            cands.append((round(info["val_J_hat"], 9), self.design(c, arm)["fleet"], k, c, arm))
        if not cands:
            return None
        cands.sort(key=lambda x: x[:3])
        return cands[0]

    def point2b(self, ksets=None) -> List[Dict]:
        rows = []
        for (inst, L, wr), byk in sorted(self.groups().items()):
            if 1 not in byk:
                continue
            kmax_avail = max(byk)
            sets = ksets or [tuple(range(1, km + 1)) for km in range(2, kmax_avail + 1)]
            for K in sets:
                if not all(k in byk for k in K):
                    continue
                for track, (uq, uc, oq, od, oc), metric, sk in (
                        ("E", ("UQ", "UC_E", "OQ", "OD_E", "OC_E"), "J_hat", "E"),
                        ("S", ("UQ_S", "UC_S", "OQ_S", "OD_S", "OC_S"), "S_sys", "S")):
                    c1 = byk[1]
                    if not (self.has(c1, uq) and self.has(c1, uc)):
                        continue
                    bq = self._best_over_k(byk, K, uq, oq, sk)
                    bd = self._best_over_k(byk, K, uc, od, sk)
                    bc = self._best_over_k(byk, K, uc, oc, sk)
                    if bq is None or bd is None:
                        continue
                    t = [(1, bq[3], bq[4]), (1, c1, uc), (-1, c1, uq), (-1, bd[3], bd[4])]
                    res = {"instance": inst, "Lambda": L, "wr": wr, "K": list(K), "track": track,
                           "O_Q": {"k": bq[2], "arm": bq[4]}, "O_D": {"k": bd[2], "arm": bd[4]},
                           "I_rule": self.judged(t, metric, c1, uq),
                           "Delta_district_Q": self.contrast([(1, c1, uq), (-1, bq[3], bq[4])], metric),
                           "Delta_rule_U": self.contrast([(1, c1, uq), (-1, c1, uc)], metric),
                           "Delta_combined": self.contrast([(1, c1, uq), (-1, bd[3], bd[4])], metric)}
                    other = "S_sys" if metric == "J_hat" else "J_hat"
                    res[f"I_rule|{other}"] = self.judged(t, other, c1, uq)
                    res["I_rule|mean_total_h"] = self.contrast(t, "mean_total_h")
                    res["I_rule|provider_total_rate"] = self.contrast(t, "provider_total_rate")
                    if bc is not None:
                        tc = [(1, bq[3], bq[4]), (1, c1, uc), (-1, c1, uq), (-1, bc[3], bc[4])]
                        res["I_rule_common"] = self.contrast(tc, metric)
                        res["O_C"] = {"k": bc[2], "arm": bc[4]}
                    # which policy wins where (levels, not interactions)
                    res["levels"] = {n: self.metrics(cc, a)[metric] for n, cc, a in
                                     (("U_Q", c1, uq), ("U_C", c1, uc), ("O_Q", bq[3], bq[4]),
                                      ("O_D", bd[3], bd[4]))}
                    res["levels_S_sys"] = {n: self.metrics(cc, a)["S_sys"] for n, cc, a in
                                           (("U_Q", c1, uq), ("U_C", c1, uc), ("O_Q", bq[3], bq[4]),
                                            ("O_D", bd[3], bd[4]))}
                    res["levels_mean_min"] = {n: 60 * self.metrics(cc, a)["mean_total_h"] for n, cc, a in
                                              (("U_Q", c1, uq), ("U_C", c1, uc), ("O_Q", bq[3], bq[4]),
                                               ("O_D", bd[3], bd[4]))}
                    rows.append(res)
        return rows

    # ------------------------------------------------------------------
    def projection_family(self, members: List[Tuple[Dict, str]], level: float = 0.95) -> Dict:
        """Simultaneous bands over every district score of every (cell, arm)."""
        dev, thetas = [], {}
        undefined = 0
        for c, arm in members:
            arr = self.arrays(c, arm)
            H = c["config"]["horizon_h"]
            ones = np.ones((1, arr["cost"].shape[1]), dtype=np.int64)
            th, _ = district_theta(arr, ones, H, c["wr"])
            tb, und = district_theta(arr, self.W(c), H, c["wr"])
            undefined += int(und.any(axis=0).sum())
            thetas[(c["cell_id"], arm)] = (th[:, 0], c)
            dev.append(np.abs(tb - th))
        D = np.nanmax(np.vstack(dev), axis=0)
        q = float(np.quantile(D, level))
        bands = {}
        for (cid, arm), (th, c) in thetas.items():
            F = c["params"]["ell"] * self.design(c, arm)["fleet"]
            bands[(cid, arm)] = {"J": float(F + th.max()), "L": float(F + (th - q).max()),
                                 "U": float(F + (th + q).max())}
        return {"q": q, "undefined_replicates": undefined, "bands": bands}

    @staticmethod
    def project(bands, terms) -> Tuple[float, float, float]:
        pt = sum(w * bands[(c["cell_id"], a)]["J"] for w, c, a in terms)
        lo = sum(w * (bands[(c["cell_id"], a)]["L"] if w > 0 else bands[(c["cell_id"], a)]["U"])
                 for w, c, a in terms)
        hi = sum(w * (bands[(c["cell_id"], a)]["U"] if w > 0 else bands[(c["cell_id"], a)]["L"])
                 for w, c, a in terms)
        return float(pt), float(lo), float(hi)

    def formal_audit(self, audit=AUDIT) -> Dict:
        """Projection intervals for B-D (Track M designs) and I_diff (Track E), six cells."""
        out = {}
        for track, arms, contrast in (
                ("M", ("A", "B", "D"), lambda c: [(1, c, "B"), (-1, c, "D")]),
                ("M+cal", ("A+cal", "B+cal", "D+cal"), lambda c: [(1, c, "B+cal"), (-1, c, "D+cal")]),
                ("E", ("OC_E", "RD_E", "RC_E", "OD_E"),
                 lambda c: [(1, c, "OC_E"), (1, c, "RD_E"), (-1, c, "RC_E"), (-1, c, "OD_E")])):
            cells = [self.find(*a) for a in audit]
            cells = [c for c in cells if c is not None and all(self.has(c, x) for x in arms)]
            if not cells:
                continue
            fam = self.projection_family([(c, a) for c in cells for a in arms])
            res = {"q": fam["q"], "undefined_replicates": fam["undefined_replicates"], "cells": {}}
            for c in cells:
                pt, lo, hi = self.project(fam["bands"], contrast(c))
                ref = "A" if track == "M" else ("A+cal" if track == "M+cal" else "RC_E")
                d = self.margin(c, ref, "J_hat")
                res["cells"][c["cell_id"]] = {"contrast": "B-D" if track.startswith("M") else "I_diff",
                                              "point": pt, "lo": lo, "hi": hi, "delta": d,
                                              "verdict": verdict(lo, hi, d) if d else "undefined"}
            out[track] = res
        return out

    def precision_plan(self, candidates=(50, 100, 200, 400)) -> Dict:
        """Pilot rule: smallest count whose projected half-width <= margin / 2."""
        rows = []
        for a in AUDIT:
            c = self.find(*a)
            if c is None:
                continue
            S = c["scenario_sets"]["test"]["n_scen"]
            for name, terms, ref in (
                    ("B-D (M, J_hat)", [(1, c, "B"), (-1, c, "D")], "A"),
                    ("B-D (M+cal, J_hat)", [(1, c, "B+cal"), (-1, c, "D+cal")], "A+cal"),
                    ("I_diff (E, J_hat)", [(1, c, "OC_E"), (1, c, "RD_E"), (-1, c, "RC_E"), (-1, c, "OD_E")], "RC_E")):
                if not all(self.has(c, x) for _, _, x in terms):
                    continue
                r = self.contrast(terms, "J_hat")
                hw = (r["hi"] - r["lo"]) / 2.0
                d = self.margin(c, ref, "J_hat")
                proj = {n: hw * np.sqrt(S / n) for n in candidates}
                need = next((n for n in candidates if d and proj[n] <= d / 2), None)
                rows.append({"cell": c["cell_id"], "contrast": name, "pilot_S": S,
                             "pilot_halfwidth": hw, "delta": d, "projected": proj,
                             "smallest_sufficient": need})
        needs = [r["smallest_sufficient"] for r in rows]
        choice = max([n for n in needs if n is not None], default=None)
        if any(n is None for n in needs):
            choice = max(candidates)
        return {"rows": rows, "chosen_n_test": choice,
                "insufficient_even_at_max": [r["cell"] + " " + r["contrast"] for r in rows
                                             if r["smallest_sufficient"] is None]}


# ---------------------------------------------------------------- extensions
def anchor_sensitivity(cp: "Campaign") -> List[Dict]:
    """Operational I_diff with the reference built at 30 and 120 minutes."""
    rows = []
    for c in sorted(cp.cells.values(), key=lambda c: c["cell_id"]):
        if c["k"] < 2:
            continue
        for tr, (oc, od, rc, rd), metric in (("E", ("OC_E", "OD_E", "RC_E", "RD_E"), "J_hat"),
                                             ("S", ("OC_S", "OD_S", "RC_S", "RD_S"), "S_sys")):
            for a in (60, 30, 120):
                suf = "" if a == 60 else f"@a{a}"
                arms = (oc, rd + suf, rc + suf, od)
                if all(cp.has(c, x) for x in arms):
                    t = [(1, c, oc), (1, c, rd + suf), (-1, c, rc + suf), (-1, c, od)]
                    r = cp.judged(t, metric, c, rc + suf)
                    rows.append({"cell": c["cell_id"], "track": tr, "anchor_min": a,
                                 "I_diff": r["point"], "lo": r["lo"], "hi": r["hi"],
                                 "rel": r["rel"], "verdict": r["verdict"]})
    return rows


def burden_summary(cp: "Campaign") -> Dict:
    """Do joint designs give long headways to districts with long access or thin demand?

    Rank correlations, over every district of every k > 1 cell, between the
    headway and (a) access distance K, (b) demand share, (c) route growth per
    unit of demand; reported for A (common, by construction no variation),
    B and D.
    """
    from scipy.stats import spearmanr
    out = {}
    for arm in ("B", "D", "RD_M", "OD_E", "OD_S"):
        hs, Ks, ms, al = [], [], [], []
        spread = []
        for c in cp.cells.values():
            if c["k"] < 2:
                continue
            b = (c.get("burden") or {}).get(arm)
            if not b:
                continue
            h = [x["headway_min"] for x in b]
            if any(v is None for v in h):
                continue
            spread.append(max(h) / min(h))
            for x in b:
                hs.append(x["headway_min"]); Ks.append(x["access_K_km"]); ms.append(x["mass"])
                al.append(x["route_growth_alpha"] / max(np.sqrt(x["mass"]), 1e-12))
        if len(hs) < 5:
            continue
        out[arm] = {"n_districts": len(hs),
                    "rho_headway_access": float(spearmanr(hs, Ks)[0]),
                    "rho_headway_mass": float(spearmanr(hs, ms)[0]),
                    "rho_headway_alpha_per_sqrt_mass": float(spearmanr(hs, al)[0]),
                    "median_headway_spread_ratio": float(np.median(spread)),
                    "cells": len(spread)}
    return out


def search_audit_summary(sa: List[Dict], cp: "Campaign") -> List[Dict]:
    rows = []
    for r in sa:
        c = cp.cells.get(r["cell_id"])
        delta = None
        if c is not None:
            delta = MARGIN_FRAC * abs(r["primary"]["A"])
        change = r["audited"]["B-D"] - r["primary"]["B-D"]
        mu = r.get("menu_audit_primary_designs", {})
        rows.append({"cell": r["cell_id"], "seed": r["seed"],
                     "B-D_primary": r["primary"]["B-D"], "B-D_audited": r["audited"]["B-D"],
                     "A_improved": r["primary"]["A"] - r["audited"]["A"],
                     "D_improved": r["primary"]["D"] - r["audited"]["D"],
                     "change": change, "delta": delta,
                     "label": ("search-sensitive" if delta is not None and abs(change) > delta
                               else "stable under 4x budget"),
                     "search_error_flag": r["search_error_flag"],
                     "menu_fine_minus_primary": mu.get("fine_minus_primary"),
                     "menu_B-D_fine": (mu.get("fine") or {}).get("B-D"),
                     "boundary_hits": sum(sum(v.get("at_boundary", [])) for k2, v in
                                          (mu.get("primary") or {}).items() if isinstance(v, dict)),
                     "continuous_B-D": ((mu.get("continuous") or {}).get("B", {}).get("J", np.nan) -
                                        (mu.get("continuous") or {}).get("D", {}).get("J", np.nan))})
    return rows


def boundary_headways(cp: "Campaign", menu=(1.0, 180.0)) -> Dict:
    """Locked designs whose headway sits on the edge of the finite menu."""
    hits = Counter_ = {}
    for c in cp.cells.values():
        for arm in c.get("test", {}):
            if "@" in arm:
                continue
            d = cp.design(c, arm)
            cm = [60 * x for x in d["c_h"] if x is not None]
            n = sum(1 for x in cm if abs(x - menu[0]) < 1e-6 or abs(x - menu[1]) < 1e-6)
            if n:
                hits.setdefault(arm, []).append(c["cell_id"])
    return {a: {"n": len(v), "cells": v[:6]} for a, v in hits.items()}


def external_winners(ext_rows: List[Dict]) -> List[Dict]:
    """Per regime and metric, which architecture is lowest (on test)."""
    metrics = {"S_sys": "aggregate score", "provider_total_rate": "provider cost/h",
               "mean_total_h": "mean passenger time", "p95_total_h": "p95 passenger time",
               "fleet": "fleet", "late_dispatch_frac": "late departures"}
    out = []
    for r in ext_rows:
        arms = [a for a in ("X_joint", "X_carlsson_rec", "X_count") if a in r["test"]]
        if len(arms) < 2:
            continue
        row = {"cell": r["cell"], "Lambda": r["Lambda"], "wr": r["wr"], "fleet_cap": r["fleet_cap"],
               "horizon_h": r["horizon_h"]}
        for m, name in metrics.items():
            vals = {a: r["test"][a][m] for a in arms}
            best = min(vals.values())
            row[name] = sorted(a for a, v in vals.items() if abs(v - best) <= 1e-9 * max(1, abs(best)))
        out.append(row)
    return out
