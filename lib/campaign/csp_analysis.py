"""Plan v4 analysis: tables, contrasts, families and service evidence (sections 4, 8, 9).

Reads each regime's selection.json (locked before test) and result.json, and
the saved (district x scenario) test aggregates.  Every interval is conditional
on the frozen candidate and selection pipeline.  Contrasts use provider cost on
test; an interaction is "admissible" only when every component design was
selected and passes its requested limits on test (point estimates), otherwise
it is reported as a non-admissible or missing contrast, never dropped.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from lib.campaign.csp_regime import design_key
from lib.campaign.csp_stats import (COST_LEVEL, SERVICE_LEVEL, cell_multiplicities, contrast,
                                    design_service, family_service, judge, max_dev_band, pointwise)

ELL = 4.0
MARGIN_FRAC = 0.02
AUDIT6 = [("uniform", 25.0, 4), ("uniform", 100.0, 4), ("far", 25.0, 4), ("far", 100.0, 4),
          ("pittsburgh", 25.0, 3), ("pittsburgh", 100.0, 3)]


class Regime:
    def __init__(self, root: str, rid: str):
        self.root = root
        self.rid = rid
        self.dir = os.path.join(root, "regimes", rid)
        with open(os.path.join(self.dir, "selection.json")) as fh:
            self.sel = json.load(fh)
        with open(os.path.join(self.dir, "result.json")) as fh:
            self.res = json.load(fh)
        self.spec = self.sel["regime"]
        self.H = float(self.spec["horizon_h"])
        self.S = int(self.res["scenario_sets"]["test"]["n_scen"])
        self._arr = {}
        self._W = None

    @property
    def W(self):
        if self._W is None:
            self._W = cell_multiplicities(self.rid, self.S)
        return self._W

    def limits(self) -> List[str]:
        return [f"{a:g}/{b:g}" for a, b in self.spec["limits"]]

    def pick(self, arm: str, tag: str) -> Optional[Dict]:
        """Locked design, validation/design-set scores, test metrics and status."""
        r = self.sel["arms"].get(arm, {}).get(tag)
        if r is None:
            return None
        out = {"arm": arm, "tag": tag, "selection_status": r.get("status"),
               "n_candidates": r.get("n_candidates"), "n_admissible": r.get("n_admissible")}
        if r.get("design") is None:
            out["status"] = r.get("status")
            return out
        dk = design_key(r["design"])
        t = self.res["tests"][dk]
        out.update(design=r["design"], dk=dk, validation=r.get("validation"),
                   design_set=r.get("design_set"), test=t,
                   status=self.res["status"][arm][tag])
        return out

    def arr(self, dk: str) -> Dict[str, np.ndarray]:
        if dk not in self._arr:
            with np.load(os.path.join(self.dir, "test", dk, "scenario_metrics.npz")) as z:
                self._arr[dk] = {k: z[k] for k in z.files}
        return self._arr[dk]


def load_regimes(root: str) -> Dict[str, Regime]:
    out = {}
    base = os.path.join(root, "regimes")
    for rid in sorted(os.listdir(base)) if os.path.isdir(base) else ():
        d = os.path.join(base, rid)
        if rid.startswith("exact3__"):
            continue            # exact 3x3 module: its own layout, read by csp_report.exact3_table
        if os.path.exists(os.path.join(d, "result.json")) and \
                os.path.exists(os.path.join(d, "selection.json")):
            out[rid] = Regime(root, rid)
    return out


# ---------------------------------------------------------------------------
# rows of the main table (plan 9.1)
# ---------------------------------------------------------------------------

def is_primary(arm: str) -> bool:
    """Main-table arms; seed diagnostics and audit domains go to their own tables."""
    return not any(x in arm for x in ("#s", "~nohist", "@a", "fine"))


def service_of(reg: Regime, p: Dict) -> Dict:
    tT, tW = (float(x) for x in p["tag"].split("/"))
    return design_service(reg.arr(p["dk"]), tT, tW, reg.W)


def main_rows(regs: Dict[str, Regime]) -> List[Dict]:
    rows = []
    for rid, reg in regs.items():
        for arm in sorted(reg.sel["arms"]):
            if not is_primary(arm):
                continue
            for tag in reg.limits():
                p = reg.pick(arm, tag)
                if p is None:
                    continue
                row = {"regime": rid, "module": reg.spec["module"], "instance": reg.sel["instance"]["name"],
                       "Lambda": reg.spec["Lambda"], "horizon_h": reg.H, "limits": tag, "arm": arm,
                       "admissible_k": arm.split("^K")[1] if "^K" in arm else
                       (arm.split("@k")[1] if "@k" in arm else ("1" if arm.startswith("U_") else "1-12")),
                       "status": p.get("status"), "n_candidates": p.get("n_candidates"),
                       "n_admissible_validation": p.get("n_admissible")}
                if p.get("design") is not None:
                    m = p["test"]["metrics"]
                    sv = service_of(reg, p)
                    row.update({
                        "selected_k": m["k"], "fleet": m["fleet"],
                        "provider_cost": m["provider_total_rate"], "fleet_cost": m["fleet_cost_rate"],
                        "nonfleet_cost": m["provider_nonfleet_rate"],
                        "mean_wait_min": 60 * m["mean_wait_h"], "p95_wait_min": 60 * m["p95_wait_h"],
                        "worst_district_p95_wait_min": m["worst_district_p95_wait_min"],
                        "mean_ride_min": 60 * m["mean_ride_h"], "mean_total_min": 60 * m["mean_total_h"],
                        "worst_district_mean_total_min": m["worst_district_mean_total_min"],
                        "p95_total_min": 60 * m["p95_total_h"], "p90_total_min": 60 * m["p90_total_h"],
                        "late_departure_frac": m["late_dispatch_frac"],
                        "tour_cycle_exceed_frac": m["tour_cycle_exceed_frac"],
                        "deferred_frac": m["deferred_frac"], "clearance_h_mean": m["clearance_h_mean"],
                        "route": m["route"], "headways_min": [d["headway_min"] for d in p["test"]["districts"]],
                        "V": [d["V"] for d in p["test"]["districts"]],
                        "validation_cost": p["validation"]["cost"],
                        "design_cost": (p.get("design_set") or {}).get("cost"),
                        "service_label": sv["label"], "exceed_band_q_arcsine": sv["exceed_band_q_arcsine"],
                        "mean_band_q_min": sv["mean_band_q"],
                        "fleet_at_cap": bool(m["fleet"] >= reg.spec["fleet_cap"]),
                        "labels": p["design"]["labels"], "tags": p["design"].get("tags", [])})
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# contrasts (plan 4.2 - 4.5)
# ---------------------------------------------------------------------------

def _components(reg: Regime, coef: Dict[str, float], tag: str):
    picks = {a: reg.pick(a, tag) for a in coef}
    missing = [a for a, p in picks.items() if p is None or p.get("design") is None]
    if missing:
        return picks, "missing: " + ", ".join(f"{a} ({(picks[a] or {}).get('status', 'not run')})"
                                              for a in missing)
    bad = [a for a, p in picks.items() if p["status"] != "selected/test-pass"]
    if bad:
        return picks, "non-admissible-design contrast (descriptive): " + ", ".join(
            f"{a} {picks[a]['status']}" for a in bad)
    return picks, "admissible"


def contrast_row(reg: Regime, name: str, coef: Dict[str, float], tag: str, ref: str) -> Dict:
    picks, status = _components(reg, coef, tag)
    row = {"regime": reg.rid, "contrast": name, "limits": tag, "status": status,
           "components": {a: (None if p is None or p.get("design") is None else
                              p["test"]["metrics"]["provider_total_rate"]) for a, p in picks.items()}}
    if status.startswith("missing"):
        return row
    arms = {a: (reg.arr(p["dk"]), p["design"]["fleet"]) for a, p in picks.items()}
    rp = picks.get(ref) or reg.pick(ref, tag)
    if ref not in arms and rp is not None and rp.get("design") is not None:
        arms[ref] = (reg.arr(rp["dk"]), rp["design"]["fleet"])
    c = contrast(arms, coef, ELL, reg.H, reg.W, ref=ref if ref in arms else None)
    lo, hi = pointwise(c["boot"], COST_LEVEL)
    ref_design = None if rp is None or rp.get("design_set") is None else rp["design_set"].get("cost")
    margin = MARGIN_FRAC * ref_design if ref_design else None
    row.update(point=c["point"], lo=lo, hi=hi, boot=c["boot"],
               pct=c.get("pct_point"), pct_lo=pointwise(c["pct_boot"])[0] if "pct_boot" in c else None,
               pct_hi=pointwise(c["pct_boot"])[1] if "pct_boot" in c else None,
               margin=margin, ref_design_cost=ref_design,
               verdict_pointwise=judge(c["point"], lo, hi, margin) if margin else "undefined")
    return row


def rq_contrasts(regs: Dict[str, Regime]) -> Dict[str, List[Dict]]:
    out = {"RQ1": [], "RQ2a": [], "RQ2b": [], "RQ3": []}
    for rid, reg in regs.items():
        ks = [k for k in reg.spec["ks"] if k >= 2]
        for tag in reg.limits():
            for k in ks:
                if f"A@k{k}" in reg.sel["arms"]:
                    out["RQ1"].append(contrast_row(reg, f"A-B k{k}", {f"A@k{k}": 1, f"B@k{k}": -1}, tag, f"A@k{k}"))
                    out["RQ1"].append(contrast_row(reg, f"B-D k{k}", {f"B@k{k}": 1, f"D@k{k}": -1}, tag, f"A@k{k}"))
                if f"R_C@k{k}" in reg.sel["arms"]:
                    out["RQ2a"].append(contrast_row(
                        reg, f"I_diff k{k}", {f"A@k{k}": 1, f"R_D@k{k}": 1, f"R_C@k{k}": -1, f"D@k{k}": -1},
                        tag, f"R_C@k{k}"))
            for K in ("1234", "12"):
                if f"O_D^K{K}" in reg.sel["arms"] and f"O_Q^K{K}" in reg.sel["arms"]:
                    out["RQ2b"].append(contrast_row(
                        reg, f"I_rule K{K}", {f"O_Q^K{K}": 1, "U_C": 1, "U_Q": -1, f"O_D^K{K}": -1},
                        tag, "U_Q"))
                    out["RQ2b"].append(contrast_row(
                        reg, f"I_rule(C) K{K}", {f"O_Q^K{K}": 1, "U_C": 1, "U_Q": -1, f"O_C^K{K}": -1},
                        tag, "U_Q"))
            for other in ("O_Q^K1234", "O_C^K1234", "X_Q^K1234", "X_R^K1234", "X_1"):
                if "O_D^K1234" in reg.sel["arms"] and other in reg.sel["arms"]:
                    out["RQ3"].append(contrast_row(reg, f"{other} - O_D^K1234",
                                                   {other: 1, "O_D^K1234": -1}, tag, "O_D^K1234"))
    return out


def family_band(rows: List[Dict], level: float = COST_LEVEL) -> Dict:
    """Simultaneous max-deviation band over a declared family of cost contrasts.

    Cells have independent test demand, so each cell's replicates come from its
    own multiplicities; the band is still simultaneous over the family.  As
    amended (amendment 1), the band covers the DEFINED members; members without
    a locked design stay in the ledger with their status instead of voiding the
    family (plan 8.3: never replace a failed member with another cell)."""
    if not rows:
        return {"status": "empty family (its regimes are not in this root)", "n": 0}
    defined = [r for r in rows if r.get("boot") is not None]
    missing = [{"regime": r["regime"], "contrast": r["contrast"], "limits": r["limits"],
                "status": r["status"]} for r in rows if r.get("boot") is None]
    out = {"n": len(rows), "n_defined": len(defined), "missing": missing, "rows": []}
    if not defined:
        out.update(status="no defined member", q=None)
        return out
    band = max_dev_band(np.array([r["point"] for r in defined]), np.vstack([r["boot"] for r in defined]),
                        level)
    out.update(status=band["status"] if not missing else f"{band['status']}; {len(missing)} member(s) missing",
               q=band["q"])
    for r in defined:
        lo, hi = r["point"] - band["q"], r["point"] + band["q"]
        v = judge(r["point"], lo, hi, r["margin"]) if r["margin"] else "undefined"
        if r["status"] != "admissible":
            v = f"{v} (descriptive: non-admissible design)"
        out["rows"].append({"regime": r["regime"], "contrast": r["contrast"], "limits": r["limits"],
                            "point": r["point"], "lo": lo, "hi": hi, "margin": r["margin"],
                            "status": r["status"], "verdict": v})
    return out


def families(regs: Dict[str, Regime], contrasts: Dict[str, List[Dict]]) -> Dict:
    f1 = []
    for name, L, k in AUDIT6:
        rid = f"core__{name}__L{L:g}"
        for r in contrasts["RQ1"] + contrasts["RQ2a"]:
            if r["regime"] == rid and r["limits"] == "20/10" and r["contrast"] in (f"B-D k{k}", f"I_diff k{k}"):
                f1.append(r)
    f2 = []
    for L in (25.0, 100.0):
        rid = f"arch4x__pittsburgh__L{L:g}"
        for r in contrasts["RQ2b"] + contrasts["RQ3"]:
            if r["regime"] == rid and r["contrast"] in ("I_rule K1234", "O_Q^K1234 - O_D^K1234",
                                                        "X_Q^K1234 - O_D^K1234", "X_R^K1234 - O_D^K1234"):
                f2.append(r)
    out = {"F1": family_band(f1), "F2": family_band(f2)}
    # service families of the same designs, 97.5% for means and exceedances each
    for fname, rows in (("F1", f1), ("F2", f2)):
        members, seen = [], set()
        for r in rows:
            reg = regs.get(r["regime"])
            if reg is None:
                continue
            for arm in r["components"]:
                p = reg.pick(arm, r["limits"])
                if p is None or p.get("design") is None:
                    continue
                key = (reg.rid, arm, r["limits"])
                if key in seen:
                    continue
                seen.add(key)
                tT, tW = (float(x) for x in r["limits"].split("/"))
                members.append((f"{reg.rid}|{arm}|{r['limits']}", reg.arr(p["dk"]), tT, tW, reg.W))
        out[fname + "_service"] = family_service(members) if members else {"status": "empty"}
    return out


def search_audit(regs: Dict[str, Regime]) -> List[Dict]:
    """Baseline (core) against fourfold (audit6) selections on common test draws."""
    rows = []
    for name, L, k in AUDIT6:
        base, aud = regs.get(f"core__{name}__L{L:g}"), regs.get(f"audit6__{name}__L{L:g}__k{k}")
        if base is None or aud is None:
            continue
        row = {"cell": f"{name} L{L:g} k{k}", "limits": "20/10"}
        for arm in (f"A@k{k}", f"B@k{k}", f"D@k{k}", f"R_C@k{k}", f"R_D@k{k}", f"O_Q@k{k}"):
            for lab, reg in (("baseline", base), ("fourfold", aud)):
                p = reg.pick(arm, "20/10")
                row[f"{arm}|{lab}"] = None if p is None or p.get("design") is None else {
                    "test_cost": p["test"]["metrics"]["provider_total_rate"],
                    "validation_cost": p["validation"]["cost"], "labels": p["design"]["labels"],
                    "status": p["status"]}
        for lab, reg in (("baseline", base), ("fourfold", aud)):
            for c in ("B-D", "I_diff"):
                coef = ({f"B@k{k}": 1, f"D@k{k}": -1} if c == "B-D" else
                        {f"A@k{k}": 1, f"R_D@k{k}": 1, f"R_C@k{k}": -1, f"D@k{k}": -1})
                r = contrast_row(reg, c, coef, "20/10", f"A@k{k}" if c == "B-D" else f"R_C@k{k}")
                row[f"{c}|{lab}"] = {kk: r.get(kk) for kk in ("point", "lo", "hi", "status")}
        for extra in (f"A_fine@k{k}", f"B_fine@k{k}", f"D_fine@k{k}", f"R_C@a30@k{k}", f"R_D@a30@k{k}",
                      f"R_C@a120@k{k}", f"R_D@a120@k{k}"):
            p = aud.pick(extra, "20/10")
            row[extra] = None if p is None or p.get("design") is None else {
                "test_cost": p["test"]["metrics"]["provider_total_rate"],
                "headways": [d["headway_min"] for d in p["test"]["districts"]], "status": p["status"]}
        rows.append(row)
    return rows


def strip(obj):
    """Drop bootstrap vectors before saving."""
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in ("boot", "pct_boot")}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj
