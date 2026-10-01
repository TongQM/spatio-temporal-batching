"""Plan v4 report: every table of section 9.1 and the claim-supporting summaries."""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

from lib.campaign.csp_analysis import (AUDIT6, families, load_regimes, main_rows, rq_contrasts,
                                       search_audit, strip)
from lib.campaign.csp_regime import make_instance, params
from lib.campaign.partition import districts


def _f(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}"


def partition_change(inst, a, b) -> Dict:
    """Blocks that must move to turn partition a into b, and their demand share."""
    da, db = districts(a), districts(b)
    # best matching of districts by overlap (k <= 4: brute force)
    import itertools
    best = 0
    for perm in itertools.permutations(range(len(db)), min(len(da), len(db))):
        best = max(best, sum(len(set(da[i]) & set(db[j])) for i, j in enumerate(perm)))
    moved = inst.n - best
    # demand share of blocks whose district changes under that matching
    share = None
    for perm in itertools.permutations(range(len(db)), min(len(da), len(db))):
        if sum(len(set(da[i]) & set(db[j])) for i, j in enumerate(perm)) == best:
            stay = set()
            for i, j in enumerate(perm):
                stay |= set(da[i]) & set(db[j])
            share = float(sum(inst.prob[x] for x in range(inst.n) if x not in stay))
            break
    return {"blocks_moved": int(moved), "demand_share_moved": share}


def burden_of(inst, P, design) -> List[Dict]:
    from lib.campaign.cells import burden
    c_h = [None if c is None else c / 60.0 for c in design["c_min"]]
    return burden(inst, P, design["labels"], c_h, design["V"])


def rq1_details(regs) -> List[Dict]:
    out = []
    for rid, reg in regs.items():
        if reg.spec["module"] not in ("core", "control", "audit6", "odd", "arch4x", "arch24", "resource"):
            continue
        inst = make_instance(reg.spec["inst"])
        from lib.campaign.csp_regime import RegimeSpec
        P = params(RegimeSpec.from_json(reg.spec))
        for tag in reg.limits():
            for k in [k for k in reg.spec["ks"] if k >= 2]:
                A, B, D = (reg.pick(f"{x}@k{k}", tag) for x in ("A", "B", "D"))
                if not all(p is not None and p.get("design") for p in (A, D)):
                    continue
                row = {"regime": rid, "k": k, "limits": tag,
                       "A_vs_D_partition": partition_change(inst, A["design"]["labels"], D["design"]["labels"]),
                       "headways": {n: p["design"]["c_min"] for n, p in (("A", A), ("B", B), ("D", D))
                                    if p is not None and p.get("design")},
                       "fleets": {n: p["design"]["V"] for n, p in (("A", A), ("B", B), ("D", D))
                                  if p is not None and p.get("design")},
                       "burden_A": burden_of(inst, P, A["design"]),
                       "burden_D": burden_of(inst, P, D["design"])}
                out.append(row)
    return out


def exact3_table(root) -> List[Dict]:
    rows = []
    base = os.path.join(root, "regimes")
    for rid in sorted(os.listdir(base)) if os.path.isdir(base) else ():
        if not rid.startswith("exact3__"):
            continue
        p = os.path.join(base, rid, "result.json")
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            r = json.load(fh)
        prof, L = rid.split("__")[1], float(rid.split("__L")[1])
        for row in r["rows"]:
            rows.append({"profile": prof, "Lambda": L, **{k: row[k] for k in ("k", "budget", "limits")},
                         **{pol: {kk: row[pol].get(kk) for kk in ("design_status", "planning_attainable",
                                                                  "validation", "test_status",
                                                                  "design_min_cost", "test_cost")}
                            for pol in ("C", "D", "Q")}})
    return rows


def attainability(rows) -> List[Dict]:
    """Which architecture supplies the least-cost admissible service (RQ3).

    Best-over-K arms use each regime's own allowed district counts (K1234 in the
    core, K123 under a fleet cap of 3); the arm names are normalised to ^K."""
    by = defaultdict(dict)
    for r in rows:
        a = r["arm"]
        if "^K" in a and not a.endswith("^K12"):
            a = a.split("^K")[0] + "^K"
        if a in ("O_Q^K", "O_C^K", "O_D^K", "X_Q^K", "X_R^K", "X_1", "U_Q", "U_C"):
            by[(r["regime"], r["limits"])][a] = r
    out = []
    for (rid, tag), arms in sorted(by.items()):
        adm = {a: r for a, r in arms.items() if r.get("status") == "selected/test-pass"}
        best = min(adm.items(), key=lambda kv: kv[1]["provider_cost"]) if adm else None
        out.append({"regime": rid, "limits": tag,
                    "cheapest_admissible_on_test": best[0] if best else None,
                    "cost": {a: r.get("provider_cost") for a, r in arms.items()},
                    "status": {a: r.get("status") for a, r in arms.items()},
                    "label": {a: r.get("service_label") for a, r in arms.items()},
                    "mean_wait": {a: r.get("mean_wait_min") for a, r in arms.items()},
                    "mean_ride": {a: r.get("mean_ride_min") for a, r in arms.items()},
                    "mean_total": {a: r.get("mean_total_min") for a, r in arms.items()},
                    "k": {a: r.get("selected_k") for a, r in arms.items()},
                    "fleet": {a: r.get("fleet") for a, r in arms.items()}})
    return out


def search_summary(regs) -> Dict:
    st = Counter()
    resid = Counter()
    for rid, reg in regs.items():
        for key, v in reg.sel["search"].items():
            if ":audit:" in key:
                resid[(reg.spec["module"], bool(v.get("residual_C_search_error")))] += 1
                continue
            pol = key.split(":")[2]
            st[(reg.spec["module"], pol, v["status"], v.get("detail") or "")] += 1
    return {"status": [{"module": m, "family": p, "status": s, "detail": d, "n": n}
                       for (m, p, s, d), n in sorted(st.items())],
            "residual_C_error": [{"module": m, "flag": f, "n": n} for (m, f), n in sorted(resid.items())]}


def seed_variation(regs) -> List[Dict]:
    out = []
    for rid, reg in regs.items():
        if reg.spec["module"] not in ("core", "control"):
            continue
        for tag in reg.limits():
            for k in [k for k in reg.spec["ks"] if k >= 2]:
                row = {"regime": rid, "k": k, "limits": tag}
                for arm in ("A", "D"):
                    pooled = reg.sel["arms"].get(f"{arm}@k{k}", {}).get(tag, {})
                    row[f"{arm}_pooled_val"] = (pooled.get("validation") or {}).get("cost")
                    row[f"{arm}_seed_val"] = [((reg.sel["arms"].get(f"{arm}@k{k}#s{s}", {}).get(tag) or {})
                                               .get("validation") or {}).get("cost") for s in reg.spec["seeds"]]
                out.append(row)
    return out


def nohist_sensitivity(regs) -> List[Dict]:
    out = []
    for rid, reg in regs.items():
        for arm in reg.sel["arms"]:
            if not arm.endswith("~nohist"):
                continue
            main = arm[:-len("~nohist")]
            for tag in reg.limits():
                a = reg.sel["arms"].get(main, {}).get(tag, {})
                b = reg.sel["arms"][arm].get(tag, {})
                ka = a.get("key")
                kb = b.get("key")
                out.append({"regime": rid, "arm": main, "limits": tag, "same_design": ka == kb,
                            "val_main": (a.get("validation") or {}).get("cost"),
                            "val_nohist": (b.get("validation") or {}).get("cost"),
                            "winner_historical_only": bool(a.get("design") and all(
                                t.startswith("historical") for t in a["design"]["tags"]))})
    return out


def historical_benchmarks(regs) -> List[Dict]:
    out = []
    for rid, reg in regs.items():
        for h in reg.res.get("historical_benchmarks", []):
            t = reg.res["tests"].get(h["design_key"])
            if t is None:
                continue
            m = t["metrics"]
            out.append({"regime": rid, "source": h["source"], "arm": h["arm"], "track": h["track"],
                        "cost": m["provider_total_rate"], "fleet": m["fleet"], "k": m["k"],
                        "mean_total_min": 60 * m["mean_total_h"],
                        "worst_p95_wait_min": m["worst_district_p95_wait_min"],
                        "worst_mean_total_min": m["worst_district_mean_total_min"],
                        "within_domain": m["within_fleet_domain"],
                        "passes": {tag: (not m["insufficient"] and
                                         m["worst_district_mean_total_min"] <= float(tag.split("/")[0]) + 1e-9 and
                                         m["worst_district_p95_wait_min"] <= float(tag.split("/")[1]) + 1e-9)
                                   for tag in reg.limits()}})
    return out


def policy_switch(regs) -> List[Dict]:
    out = []
    for rid, reg in regs.items():
        for tag, rows in reg.sel.get("policy_switch", {}).items():
            for r in rows:
                row = {"regime": rid, "limits": tag, "name": r["name"], "status": r["status"],
                       "validation_cost": (r.get("validation") or {}).get("cost")}
                if r.get("design"):
                    from lib.campaign.csp_regime import design_key
                    t = reg.res["tests"].get(design_key(r["design"]))
                    if t is not None:
                        m = t["metrics"]
                        tT, tW = (float(x) for x in tag.split("/"))
                        ok = (not m["insufficient"] and m["worst_district_mean_total_min"] <= tT + 1e-9 and
                              m["worst_district_p95_wait_min"] <= tW + 1e-9)
                        st = ("insufficient service evidence" if m["insufficient"] else
                              "selected/test-pass" if ok else "selected/test-violation")
                        row.update(test_cost=m["provider_total_rate"], fleet=m["fleet"],
                                   mean_wait_min=60 * m["mean_wait_h"], mean_total_min=60 * m["mean_total_h"],
                                   test_status=st)
                out.append(row)
    return out


def block_table(regs) -> List[Dict]:
    """Fixed-block outcomes of the main arms at their own pairs (plan 2.3)."""
    out = []
    for rid, reg in regs.items():
        if reg.spec["module"] not in ("core", "control"):
            continue
        for tag in reg.limits():
            tT, tW = (float(x) for x in tag.split("/"))
            for arm in ("U_C", "U_Q", "O_D^K1234", "O_C^K1234", "O_Q^K1234"):
                pk = reg.pick(arm, tag)
                if pk is None or pk.get("design") is None:
                    continue
                with open(os.path.join(reg.dir, "test", pk["dk"], "test_metrics.json")) as fh:
                    m = json.load(fh)
                bl = [b for b in m["blocks"] if b["n"]]
                out.append({"regime": rid, "limits": tag, "arm": arm,
                            "blocks_with_riders": len(bl), "min_block_riders": min(b["n"] for b in bl),
                            "blocks_over_wait_limit": sum(b["p95_wait_min"] > tW + 1e-9 for b in bl),
                            "blocks_over_mean_limit": sum(b["mean_total_min"] > tT + 1e-9 for b in bl),
                            "worst_block_mean_total_min": max(b["mean_total_min"] for b in bl),
                            "worst_block_p95_wait_min": max(b["p95_wait_min"] for b in bl)})
    return out


def module_table(rows, module) -> List[Dict]:
    keep = ("regime", "limits", "arm", "status", "selected_k", "fleet", "provider_cost", "mean_wait_min",
            "mean_ride_min", "mean_total_min", "worst_district_p95_wait_min", "worst_district_mean_total_min",
            "service_label", "late_departure_frac", "tour_cycle_exceed_frac", "route")
    return [{k: r.get(k) for k in keep} for r in rows if r["regime"].startswith(module + "__")]


def bhh_diagnostics(rows) -> Dict:
    """Late departures and realised tours longer than the vehicle cycle c*V (plan 3.4)."""
    rec = [r for r in rows if r.get("tour_cycle_exceed_frac") is not None and r.get("provider_cost") is not None]
    if not rec:
        return {}
    t = np.array([r["tour_cycle_exceed_frac"] for r in rec])
    late = np.array([r["late_departure_frac"] for r in rec])
    return {"n_designs": len(rec), "tour_cycle_exceed_median": float(np.median(t)),
            "tour_cycle_exceed_max": float(t.max()), "share_with_any_exceedance": float(np.mean(t > 0)),
            "late_departure_median": float(np.median(late)), "late_departure_max": float(late.max()),
            "passing_designs_with_late_departures_over_10pct": int(sum(
                1 for r in rec if r["status"] == "selected/test-pass" and r["late_departure_frac"] > 0.10))}


def build(root: str) -> Dict:
    regs = load_regimes(root)
    rows = main_rows(regs)
    con = rq_contrasts(regs)
    fam = families(regs, con)
    cov_p = os.path.join(root, "audit", "coverage.json")
    res = {"n_regimes": len(regs), "main": rows, "contrasts": con, "families": fam,
           "search_audit": search_audit(regs), "rq1_details": rq1_details(regs),
           "exact3": exact3_table(root), "architecture": attainability(rows),
           "search": search_summary(regs), "seed_variation": seed_variation(regs),
           "nohist": nohist_sensitivity(regs), "historical": historical_benchmarks(regs),
           "policy_switch": policy_switch(regs),
           "coverage": json.load(open(cov_p)) if os.path.exists(cov_p) else None,
           "blocks": block_table(regs), "bhh": bhh_diagnostics(rows),
           "modules": {m: module_table(rows, m) for m in ("control", "resource", "odd", "arch4x", "arch24",
                                                          "audit6")},
           "codes": {"search": sorted({str(c) for reg in regs.values() for c in reg.sel.get("search_codes", [])}),
                     "library": sorted({str(reg.sel.get("code")) for reg in regs.values()}),
                     "test": sorted({str(reg.res.get("code")) for reg in regs.values()})}}
    res = strip(res)
    os.makedirs(os.path.join(root, "analysis"), exist_ok=True)
    with open(os.path.join(root, "analysis", "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: None)
    with open(os.path.join(root, "analysis", "report.md"), "w") as fh:
        fh.write(markdown(res))
    return res


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------

def markdown(res: Dict) -> str:
    L = ["# Plan v4 results: cost with service protection", "",
         "Provider cost per horizon hour on 400 held-out test days; every district must meet both limits. "
         "Intervals are paired whole-day bootstraps, conditional on the frozen candidate and selection pipeline. "
         "BHH remains a planning filter; passing it does not certify the return-time probability.", ""]
    L += ["## Main table (central pair 20/10)", "",
          "| Regime | Arm | k | Fleet | Cost/h | Fleet/h | Nonfleet/h | Mean wait | p95 wait | Worst p95 wait | Mean ride | Mean total | Worst mean total | Test status | Service label |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in res["main"]:
        if r["limits"] != "20/10":
            continue
        if r.get("provider_cost") is None:
            L.append(f"| {r['regime']} | {r['arm']} | — | — | — | — | — | — | — | — | — | — | — | {r['status']} | — |")
            continue
        L.append(f"| {r['regime']} | {r['arm']} | {r['selected_k']} | {r['fleet']} | {_f(r['provider_cost'])} | "
                 f"{_f(r['fleet_cost'])} | {_f(r['nonfleet_cost'])} | {_f(r['mean_wait_min'])} | {_f(r['p95_wait_min'])} | "
                 f"{_f(r['worst_district_p95_wait_min'])} | {_f(r['mean_ride_min'])} | {_f(r['mean_total_min'])} | "
                 f"{_f(r['worst_district_mean_total_min'])} | {r['status']} | {r['service_label']} |")
    for name, key in (("RQ1: A−B and B−D", "RQ1"), ("RQ2a: I_diff", "RQ2a"), ("RQ2b: I_rule", "RQ2b"),
                      ("RQ3: architecture cost differences", "RQ3")):
        L += ["", f"## {name}", "",
              "| Regime | Contrast | Pair | Point | 95% pointwise | % of reference | Margin | Pointwise verdict | Status |",
              "|---|---|---|---:|---|---|---:|---|---|"]
        for r in res["contrasts"][key]:
            if "point" not in r:
                L.append(f"| {r['regime']} | {r['contrast']} | {r['limits']} | — | — | — | — | — | {r['status']} |")
                continue
            pct = "—" if r.get("pct") is None else f"{r['pct']:.1f} [{_f(r.get('pct_lo'), 1)}, {_f(r.get('pct_hi'), 1)}]"
            L.append(f"| {r['regime']} | {r['contrast']} | {r['limits']} | {_f(r['point'])} | "
                     f"[{_f(r['lo'])}, {_f(r['hi'])}] | {pct} | {_f(r.get('margin'))} | "
                     f"{r['verdict_pointwise']} | {r['status']} |")
    for fname in ("F1", "F2"):
        f = res["families"][fname]
        L += ["", f"## Family {fname} (95% simultaneous cost band)", "", f"Status: {f.get('status')}; q = {_f(f.get('q'))}", ""]
        for m in f.get("missing", []):
            L.append(f"- missing member: {m['regime']} {m['contrast']} {m['limits']}: {m['status']}")
        if f.get("rows"):
            L += ["", "| Regime | Contrast | Pair | Point | Band | Margin | Verdict | Status |", "|---|---|---|---:|---|---:|---|---|"]
            for r in f["rows"]:
                L.append(f"| {r['regime']} | {r['contrast']} | {r['limits']} | {_f(r['point'])} | "
                         f"[{_f(r['lo'])}, {_f(r['hi'])}] | {_f(r.get('margin'))} | {r['verdict']} | {r['status']} |")
        s = res["families"].get(fname + "_service", {})
        if s.get("labels"):
            L += ["", f"Service family ({s['level_each']:.3f} each for means and exceedances): mean q = "
                      f"{_f(s['mean_band_q'], 3)} min, exceedance q (arcsine scale) = {_f(s['exceed_band_q_arcsine'], 4)}", ""]
            for n, lab in s["labels"].items():
                L.append(f"- {n}: {lab}")
    if res.get("exact3"):
        L += ["", "## Exact 3×3 tight-fleet module", "",
              "| Profile | Λ | k | Budget | Pair | C (design) | D (design) | Q (design) | C test | D test |", "|---|---:|---:|---:|---|---|---|---|---|---|"]
        for r in res["exact3"]:
            L.append(f"| {r['profile']} | {r['Lambda']:g} | {r['k']} | {r['budget']} | {r['limits']} | "
                     f"{r['C']['design_status']} | {r['D']['design_status']} | {r['Q']['design_status']} | "
                     f"{r['C'].get('test_status') or r['C']['validation']} | {r['D'].get('test_status') or r['D']['validation']} |")
    if res.get("coverage"):
        L += ["", "## Coverage audit (1,000 independent datasets per case, known targets)", "",
              "| Case | Pointwise mean | Pointwise exceedance | Band mean (97.5%) | Band exceedance (97.5%) | Joint service (95%) | Contrast pointwise | Contrast band | Supported rate |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for c in res["coverage"]:
            cv = c["coverage"]
            g = lambda k: _f(cv[k]["rate"], 3) if k in cv else "—"
            sup = "; ".join(f"{n}: {_f(v['rate'], 3)} (truth violates: {v['truth_violates']})"
                            for n, v in c["supported_rate"].items())
            L.append(f"| {c['case']} | {g('pointwise_mean_95')} | {g('pointwise_exceed_95')} | {g('band_mean_97.5')} | "
                     f"{g('band_exceed_97.5')} | {g('joint_service_95')} | {g('contrast_pointwise_95')} | "
                     f"{g('contrast_band_95')} | {sup} |")
    for mod, title in (("control", "Matched controls"), ("resource", "Resource stress (fleet caps 3 and 6)"),
                       ("odd", "Cost-burden (ODD) compensation"), ("arch4x", "Architecture audit, fourfold search"),
                       ("arch24", "24-hour horizon"), ("audit6", "Six-cell fourfold search audit")):
        rows = [r for r in res["modules"].get(mod, []) if r.get("provider_cost") is not None or r.get("status")]
        if not rows:
            continue
        L += ["", f"## {title}", "",
              "| Regime | Pair | Arm | k | Fleet | Cost/h | Mean wait | Mean ride | Mean total | Worst p95 wait | Worst mean total | Status | Label |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for r in rows:
            if "#s" in r["arm"] or "~nohist" in r["arm"]:
                continue
            L.append(f"| {r['regime']} | {r['limits']} | {r['arm']} | {r.get('selected_k') or '—'} | {r.get('fleet') or '—'} | "
                     f"{_f(r.get('provider_cost'))} | {_f(r.get('mean_wait_min'))} | {_f(r.get('mean_ride_min'))} | "
                     f"{_f(r.get('mean_total_min'))} | {_f(r.get('worst_district_p95_wait_min'))} | "
                     f"{_f(r.get('worst_district_mean_total_min'))} | {r['status']} | {r.get('service_label') or '—'} |")
    if res.get("policy_switch"):
        L += ["", "## Policy switch on preselected partitions (k = 3)", "",
              "| Regime | Pair | Control | Status | Validation cost | Test cost | Fleet | Mean wait | Mean total | Test |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
        for r in res["policy_switch"]:
            L.append(f"| {r['regime']} | {r['limits']} | {r['name']} | {r['status']} | {_f(r.get('validation_cost'))} | "
                     f"{_f(r.get('test_cost'))} | {r.get('fleet') or '—'} | {_f(r.get('mean_wait_min'))} | "
                     f"{_f(r.get('mean_total_min'))} | {r.get('test_status') or '—'} |")
    if res.get("blocks"):
        L += ["", "## Fixed original blocks (companion to district constraints)", "",
              "| Regime | Pair | Arm | Blocks with riders | Fewest riders | Blocks over the wait limit | Blocks over the mean limit | Worst block mean total | Worst block p95 wait |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in res["blocks"]:
            if r["limits"] != "20/10":
                continue
            L.append(f"| {r['regime']} | {r['limits']} | {r['arm']} | {r['blocks_with_riders']} | {r['min_block_riders']} | "
                     f"{r['blocks_over_wait_limit']} | {r['blocks_over_mean_limit']} | {_f(r['worst_block_mean_total_min'])} | "
                     f"{_f(r['worst_block_p95_wait_min'])} |")
    if res.get("bhh"):
        b = res["bhh"]
        L += ["", "## BHH planning filter against realised tours", "",
              f"Across {b['n_designs']} selected recurring designs (main table): realised tours longer than the "
              f"vehicle cycle c·V in a median {100 * b['tour_cycle_exceed_median']:.1f}% of tours (max "
              f"{100 * b['tour_cycle_exceed_max']:.1f}%); late departures median {100 * b['late_departure_median']:.1f}% "
              f"(max {100 * b['late_departure_max']:.1f}%); {b['passing_designs_with_late_departures_over_10pct']} "
              "designs pass their service pair on test while more than 10% of departures leave late.", ""]
    L += ["", "## Search statuses", "", "| Module | Family | Status | Detail | Passes |", "|---|---|---|---|---:|"]
    for r in res["search"]["status"]:
        L.append(f"| {r['module']} | {r['family']} | {r['status']} | {r['detail']} | {r['n']} |")
    L += ["", "Residual C search error (D partition cheaper under C than the returned C):", ""]
    for r in res["search"]["residual_C_error"]:
        L.append(f"- {r['module']}: flag {r['flag']} in {r['n']} unit-pairs")
    L += ["", "Code hashes: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in res["codes"].items()), ""]
    return "\n".join(L) + "\n"
