"""Analysis for plan fleet_regime_v1: contrasts at equal fleet on test scenarios.

Every contrast compares designs simulated on the SAME test scenarios with the
SAME total fleet F; the paired scenario bootstrap resamples whole scenarios
with one set of multiplicities for every arm (lib.campaign.stats).  Verdicts
use a practical margin of 2% of the reference arm's point J_hat at that F.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

from lib.campaign.stats import boot_arm, interval, multiplicities, verdict

MARGIN_FRAC = 0.02
METRICS = ("J_hat", "S_sys", "provider_total_rate", "mean_total_h", "mean_wait_h")

RQ1 = {  # name: (terms, reference arm)
    "A-B": ([(1, "A"), (-1, "B")], "A"),
    "B-D": ([(1, "B"), (-1, "D")], "A"),
    "A-D": ([(1, "A"), (-1, "D")], "A"),
    "R_D-D": ([(1, "R_D"), (-1, "D")], "R_D"),
    "R_C-A": ([(1, "R_C"), (-1, "A")], "R_C"),
    "OC_E-OD_E": ([(1, "OC_E"), (-1, "OD_E")], "OC_E"),
    "RD_E-OD_E": ([(1, "RD_E"), (-1, "OD_E")], "RD_E"),
    "I_diff_M": ([(1, "A"), (-1, "D"), (-1, "R_C"), (1, "R_D")], "R_C"),
    "I_diff_E": ([(1, "OC_E"), (-1, "OD_E"), (-1, "RC_E"), (1, "RD_E")], "RC_E"),
    "R_Q-Q": ([(1, "R_Q"), (-1, "Q")], "R_Q"),
    "D-OD_E": ([(1, "D"), (-1, "OD_E")], "OD_E"),
}


class Cell:
    def __init__(self, cdir):
        self.rec = json.load(open(os.path.join(cdir, "cell.json")))
        self.arr = np.load(os.path.join(cdir, "arrays.npz"))
        self.H = self.rec["config"]["horizon_h"]
        self.wr = self.rec["wr"]

    def owner(self, arm):
        d = self.rec["designs"].get(arm)
        if d is None:
            return None
        return d["same_as"] or arm

    def has(self, arm, F):
        o = self.owner(arm)
        return o is not None and str(F) in self.rec["test"].get(o, {})

    def arrays(self, arm, F):
        o = self.owner(arm)
        return {x: self.arr[f"{o}|{F}|{x}"].astype(float) for x in ("cost", "n", "tot", "wait")}

    def metrics(self, arm, F):
        return self.rec["test"][self.owner(arm)][str(F)]


def _boot(cell_arm_F, W, H, wr):
    out = {}
    for key, (cell, arm, F) in cell_arm_F.items():
        a = cell.arrays(arm, F)
        out[key] = (boot_arm(a, 0, 0.0, wr, H, W),
                    boot_arm(a, 0, 0.0, wr, H, np.ones((1, W.shape[1]), dtype=np.int64)))
    return out


def contrast(terms, boots, metric, delta):
    b = sum(c * boots[k][0][metric] for c, k in terms)
    p = float(sum(c * boots[k][1][metric][0] for c, k in terms))
    lo, hi, und = interval(b)
    return {"point": p, "lo": lo, "hi": hi, "delta": delta,
            "verdict": verdict(lo, hi, delta) if delta else "undefined"}


def fleets_of(cell):
    keys = set()
    for arm, d in cell.rec["test"].items():
        keys |= set(d.keys())
    num = sorted(int(x) for x in keys if x != "unlimited")
    return num + (["unlimited"] if "unlimited" in keys else [])


def analyze(root: str) -> Dict:
    cells = {}
    for cdir in sorted(glob.glob(os.path.join(root, "cells", "*"))):
        if os.path.exists(os.path.join(cdir, "status.json")):
            c = Cell(cdir)
            cells[c.rec["cell_id"]] = c
    if not cells:
        return {"cells": [], "rq2b": []}
    S = next(iter(cells.values())).rec["scenario_sets"]["test"]["n_scen"]
    W = multiplicities(S).astype(np.float64)
    rows = []
    for cid, c in sorted(cells.items()):
        r = c.rec
        row = {"cell": cid, "instance": r["instance"]["name"], "Lambda": r["Lambda"], "wr": r["wr"],
               "k": r["k"], "designs": {a: {x: d.get(x) for x in ("c_min", "labels", "workload",
                                                                   "required_F_design", "J_model",
                                                                   "J_val", "same_as", "policy", "n_candidates")}
                                        for a, d in r["designs"].items()},
               "fleets": {}}
        for F in fleets_of(c):
            arms = [a for a in r["designs"] if c.has(a, F)]
            fr = {"arms": {a: {x: c.metrics(a, F)[x] for x in
                               ("J_hat", "S_sys", "provider_nonfleet_rate", "mean_total_h",
                                "mean_wait_h", "p95_wait_h", "late_dispatch_frac", "V")} for a in arms},
                  "contrasts": {}}
            need = {a for t, _ in RQ1.values() for _, a in t}
            boots = _boot({a: (c, a, F) for a in arms if a in need}, W, c.H, c.wr)
            for name, (terms, ref) in RQ1.items():
                if all(a in boots for _, a in terms):
                    out = {}
                    for m in ("J_hat", "S_sys"):
                        refv = fr["arms"][ref][m]
                        out[m] = contrast(terms, boots, m, MARGIN_FRAC * abs(refv))
                        out[m]["ref"] = refv
                    fr["contrasts"][name] = out
            row["fleets"][str(F)] = fr
        rows.append(row)

    # RQ2b: districting x dispatch rule, best over k by validation score;
    # model track (D, Q; k = 1 gives U_C, U_Q) and the simulation-designed benchmark (OD_E, OQ)
    groups = defaultdict(dict)
    for cid, c in cells.items():
        r = c.rec
        groups[(r["instance"]["name"], r["Lambda"], r["wr"])][r["k"]] = c

    def rq2b_for(rec_arm, cnt_arm):
        out_all = []
        for (inst, L, wr), byk in sorted(groups.items()):
            if 1 not in byk:
                continue
            pick = {}
            for arm in (rec_arm, cnt_arm):
                cand = [(c.rec["designs"][arm]["J_val"], k) for k, c in byk.items()
                        if arm in c.rec["designs"] and np.isfinite(c.rec["designs"][arm].get("J_val", np.nan))]
                if cand:
                    pick[arm] = min(cand)[1]
            if len(pick) < 2:
                continue
            kmax = max(pick.values())
            u = byk[1]
            out = {"instance": inst, "Lambda": L, "wr": wr, "k_OD": pick[rec_arm], "k_OQ": pick[cnt_arm], "fleets": {}}
            for F in fleets_of(byk[kmax]):
                spec = {"U_C": (u, rec_arm, F), "U_Q": (u, cnt_arm, F),
                        "O_D": (byk[pick[rec_arm]], rec_arm, F), "O_Q": (byk[pick[cnt_arm]], cnt_arm, F)}
                if not all(cc.has(a, FF) for cc, a, FF in spec.values()):
                    continue
                boots = _boot(spec, W, u.H, wr)
                lv = {n: float(b[1]["J_hat"][0]) for n, b in boots.items()}
                terms = [(1, "U_C"), (-1, "O_D"), (-1, "U_Q"), (1, "O_Q")]
                out["fleets"][str(F)] = {"levels": lv,
                                         "I_rule": contrast(terms, boots, "J_hat", MARGIN_FRAC * abs(lv["U_Q"])),
                                         "O_Q-O_D": contrast([(1, "O_Q"), (-1, "O_D")], boots, "J_hat",
                                                             MARGIN_FRAC * abs(lv["O_Q"]))}
            out_all.append(out)
        return out_all
    rq2b = rq2b_for("D", "Q")
    rq2b_E = rq2b_for("OD_E", "OQ")
    return {"cells": rows, "rq2b": rq2b, "rq2b_E": rq2b_E, "n_test": S, "margin_frac": MARGIN_FRAC}


if __name__ == "__main__":
    import sys
    root = sys.argv[1]
    res = analyze(root)
    os.makedirs(os.path.join(root, "analysis"), exist_ok=True)
    with open(os.path.join(root, "analysis", "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(len(res["cells"]), "cells,", len(res["rq2b"]), "RQ2b groups")
