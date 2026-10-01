"""Tables and verdict summaries for the three points, from a finished campaign."""
from __future__ import annotations

import glob
import json
import os
from collections import Counter
from typing import Dict, List

import numpy as np

from lib.campaign.analysis import AUDIT, Campaign


def _f(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def _pct(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}%"


def _ci(r, nd=2):
    return f"{_f(r['point'], nd)} [{_f(r['lo'], nd)}, {_f(r['hi'], nd)}]"


def _short(inst):
    return inst.replace("_depot-sw", "").replace("grid5_", "").replace("pittsburgh25", "PGH")


def external_rows(root: str) -> List[Dict]:
    """Pairwise architecture contrasts on each external cell's shared test set."""
    from lib.campaign.stats import boot_arm, interval, multiplicities
    import hashlib
    out = []
    for p in sorted(glob.glob(os.path.join(root, "external", "*", "cell.json"))):
        with open(p) as fh:
            c = json.load(fh)
        S = c["scenario_sets"]["test"]["n_scen"]
        seed = int(hashlib.sha256(("boot|" + c["scenario_sets"]["test"]["digest"]).encode()).hexdigest()[:8], 16)
        W = multiplicities(S, 2000, seed)
        boots = {}
        ph = os.path.join(os.path.dirname(p), "posthoc_joint_S.json")
        if os.path.exists(ph):
            with open(ph) as fh:
                phr = json.load(fh)
            if "test" in phr:
                with open(os.path.join(root, phr["dir"], "test_metrics.json")) as fh:
                    full = json.load(fh)
                c["test"]["X_joint_S (post-hoc)"] = dict(full, dir=phr["dir"])
        for arm, t in c["test"].items():
            z = np.load(os.path.join(root, t["dir"], "scenario_metrics.npz"))
            boots[arm] = boot_arm({k: z[k] for k in z.files}, t["fleet"], c["params"]["ell"],
                                  c["wr"], c["horizon_h"], W)
        row = {"cell": c["cell_id"], "instance": c["instance"]["name"], "Lambda": c["Lambda"],
               "wr": c["wr"], "fleet_cap": c["fleet_cap"], "horizon_h": c["horizon_h"],
               "architectures": c["architectures"], "controls": c.get("controls", {}),
               "sensitivities": c.get("sensitivities", {}), "test": c["test"], "pairs": {}}
        for a, b in (("X_count", "X_joint"), ("X_carlsson_rec", "X_joint"),
                     ("X_count", "X_carlsson_rec"), ("X_joint_M", "X_joint"),
                     ("X_joint_S (post-hoc)", "X_carlsson_rec"), ("X_joint_S (post-hoc)", "X_joint"),
                     ("X_joint_S (post-hoc)", "X_count")):
            if a in boots and b in boots:
                for m in ("S_sys", "provider_total_rate", "mean_total_h"):
                    d = boots[a][m] - boots[b][m]
                    lo, hi, _ = interval(d)
                    row["pairs"][f"{a}-{b}|{m}"] = {"point": c["test"][a][m] - c["test"][b][m],
                                                    "lo": lo, "hi": hi}
        out.append(row)
    return out


def build(root: str, out_dir: str = None) -> Dict:
    out_dir = out_dir or os.path.join(root, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    cp = Campaign(root)
    res = {"point1": cp.point1(), "point2a": cp.point2a(), "point2b": cp.point2b(),
           "formal_audit": {k: dict(v, cells=v["cells"]) for k, v in cp.formal_audit().items()}}
    res["external"] = external_rows(root)
    for name in ("feasibility/feasibility.json", "audit/coverage.json"):
        p = os.path.join(root, name)
        if os.path.exists(p):
            with open(p) as fh:
                res[name.split("/")[-1].replace(".json", "")] = json.load(fh)
    sa = []
    for p in sorted(glob.glob(os.path.join(root, "audit", "search", "*.json"))):
        with open(p) as fh:
            sa.append(json.load(fh))
    res["search_audit"] = sa
    from lib.campaign.analysis import (anchor_sensitivity, boundary_headways, burden_summary,
                                       external_winners, search_audit_summary)
    res["anchor_sensitivity"] = anchor_sensitivity(cp)
    res["burden"] = burden_summary(cp)
    res["search_audit_summary"] = search_audit_summary(sa, cp)
    res["boundary_headways"] = boundary_headways(cp)
    res["external_winners"] = external_winners(res["external"])
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o if not isinstance(o, tuple) else list(o))
    md = markdown(res)
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write(md)
    return res


def markdown(res: Dict) -> str:
    L = []
    w = L.append
    # ---------------- point 1
    p1 = res["point1"]
    w("## Point 1: sequential versus joint (B−D) and scheduling on fixed territories (A−B)\n")
    if p1:
        pos = sum(r["M"]["B-D"] > 1e-9 for r in p1)
        moved = sum(r["partition"]["D_differs_from_A"] for r in p1)
        w(f"Model objective (Track M, finite menu): B−D > 0 in {pos} of {len(p1)} cells; "
          f"the joint partition differs from the common-schedule partition in {moved} of {len(p1)}.\n")
        for key in ("B-D|J_hat", "B-D|S_sys", "B-D+cal|J_hat", "B-D+cal|S_sys"):
            vs = Counter(r["operational"][key]["verdict"] for r in p1 if key in r["operational"])
            if vs:
                w(f"- Operational {key.replace('|', ' on ')}: " + ", ".join(f"{k} {v}" for k, v in vs.most_common()))
        w("")
        w("| cell | A | B | D | A−B | B−D | moved | B−D op J (frozen) | B−D op S (frozen) | B−D op J (+cal) | B−D op S (+cal) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in p1:
            o = r["operational"]
            g = lambda k: (_ci(o[k]) + f" ({o[k]['verdict'].split()[0]})") if k in o else "–"
            w(f"| {_short(r['instance'])} Λ{r['Lambda']:g} w{r['wr']:g} k{r['k']} | {_f(r['M']['A'])} | "
              f"{_f(r['M']['B'])} | {_f(r['M']['D'])} | {_pct(r['M']['A-B_rel'])} | {_pct(r['M']['B-D_rel'])} | "
              f"{r['partition']['blocks_moved']} | {g('B-D|J_hat')} | {g('B-D|S_sys')} | {g('B-D+cal|J_hat')} | {g('B-D+cal|S_sys')} |")
        w("")
    sa = res.get("search_audit") or []
    if sa:
        w("### Search-attribution audit (4× budget, reciprocal starts)\n")
        w("| cell | seed | B−D primary | B−D audited | A primary → audited | D primary → audited | search-error flag |")
        w("|---|---|---|---|---|---|---|")
        for r in sa:
            w(f"| {_short(r['cell_id'])} | {r['seed']} | {_f(r['primary']['B-D'], 3)} | {_f(r['audited']['B-D'], 3)} | "
              f"{_f(r['primary']['A'], 3)} → {_f(r['audited']['A'], 3)} | {_f(r['primary']['D'], 3)} → {_f(r['audited']['D'], 3)} | "
              f"{r['search_error_flag']} |")
        w("")
    # ---------------- point 2a
    p2 = res["point2a"]
    w("## Point 2a: partition optimisation × timing differentiation (I_diff, workload reference)\n")
    if p2:
        m = [r["M"] for r in p2 if "M" in r]
        if m:
            w(f"Model objective: I_diff > 0 in {sum(x['I_diff'] > 1e-9 for x in m)}, = 0 in "
              f"{sum(abs(x['I_diff']) <= 1e-9 for x in m)}, < 0 in {sum(x['I_diff'] < -1e-9 for x in m)} "
              f"of {len(m)} cells; median I_diff/R_C {_pct(float(np.median([x['I_diff_rel'] for x in m])))}. "
              f"Reference equals the common-schedule optimum in {sum(x['reference_equals_A'] for x in m)} cells.\n")
            for a in (30, 120):
                xs = [x for x in m if f"I_diff@a{a}" in x]
                if xs:
                    w(f"- Anchor {a} min: I_diff > 0 in {sum(x[f'I_diff@a{a}'] > 1e-9 for x in xs)} of {len(xs)}.")
        for tr in ("E", "S", "M_ops", "M_ops_cal"):
            vs = Counter(r[tr]["I_diff"]["verdict"] for r in p2 if tr in r)
            if vs:
                w(f"- Operational I_diff, track {tr}: " + ", ".join(f"{k} {v}" for k, v in vs.most_common()))
        w("")
        w("| cell | I_diff M (rel) | I_diff E on Ĵ | I_diff E on S_sys | I_diff S on S_sys |")
        w("|---|---|---|---|---|")
        for r in p2:
            mm = r.get("M")
            e, s = r.get("E"), r.get("S")
            w(f"| {_short(r['instance'])} Λ{r['Lambda']:g} w{r['wr']:g} k{r['k']} | "
              f"{_f(mm['I_diff']) + ' (' + _pct(mm['I_diff_rel']) + ')' if mm else '–'} | "
              f"{_ci(e['I_diff']) if e else '–'} | {_ci(e['I_diff|S_sys']) if e else '–'} | "
              f"{_ci(s['I_diff']) if s else '–'} |")
        w("")
    # ---------------- point 2b
    p3 = res["point2b"]
    w("## Point 2b: districting × dispatch rule (I_rule), best over k in K\n")
    if p3:
        for tr in ("E", "S"):
            rows = [r for r in p3 if r["track"] == tr]
            if not rows:
                continue
            metric = "Ĵ" if tr == "E" else "S_sys"
            w(f"### Track {tr} ({metric})\n")
            w(f"I_rule verdicts: " + ", ".join(f"{k} {v}" for k, v in
                                               Counter(r['I_rule']['verdict'] for r in rows).most_common()) + "\n")
            w(f"| group | K | k(O_Q) | k(O_D) | U_Q | U_C | O_Q | O_D | I_rule | Δ_district,Q | Δ_rule,U | mean min U_Q/U_C/O_Q/O_D |")
            w("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in rows:
                lv = r["levels"]
                mn = r["levels_mean_min"]
                w(f"| {_short(r['instance'])} Λ{r['Lambda']:g} w{r['wr']:g} | {max(r['K'])} | {r['O_Q']['k']} | "
                  f"{r['O_D']['k']} | {_f(lv['U_Q'], 1)} | {_f(lv['U_C'], 1)} | {_f(lv['O_Q'], 1)} | {_f(lv['O_D'], 1)} | "
                  f"{_ci(r['I_rule'], 1)} | {_ci(r['Delta_district_Q'], 1)} | {_ci(r['Delta_rule_U'], 1)} | "
                  f"{_f(mn['U_Q'], 0)}/{_f(mn['U_C'], 0)}/{_f(mn['O_Q'], 0)}/{_f(mn['O_D'], 0)} |")
            w("")
    # ---------------- formal audit
    fa = res.get("formal_audit") or {}
    if fa:
        w("## Formal (projection) intervals on the six audit cells\n")
        for tr, v in fa.items():
            w(f"Track {tr}: q = {_f(v['q'], 3)}, undefined replicates {v['undefined_replicates']}.\n")
            w("| cell | contrast | point | projection interval | δ | verdict |")
            w("|---|---|---|---|---|---|")
            for cid, r in v["cells"].items():
                w(f"| {_short(cid)} | {r['contrast']} | {_f(r['point'])} | [{_f(r['lo'])}, {_f(r['hi'])}] | {_f(r['delta'])} | {r['verdict']} |")
            w("")
    # ---------------- external
    ex = res.get("external") or []
    if ex:
        w("## Point 3: external architectures (selected on validation S_sys, reported on test)\n")
        w("| cell | arch | k | fleet | S_sys | provider/h | mean min | p95 min | late | chosen from |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in ex:
            for arm in ("X_joint", "X_carlsson_rec", "X_count", "X_joint_M", "X_joint_S (post-hoc)"):
                t = r["test"].get(arm)
                if not t:
                    continue
                a = r["architectures"].get(arm, {})
                w(f"| {_short(r['cell'])} | {arm} | "
                  f"{t['k']} | {t['fleet']} | {_f(t['S_sys'], 1)} | {_f(t['provider_total_rate'], 1)} | "
                  f"{_f(60 * t['mean_total_h'], 1)} | {_f(60 * t['p95_total_h'], 1)} | {_f(t['late_dispatch_frac'])} | "
                  f"{a.get('n_candidates', '–')} |")
        w("")
        w("Paired differences on S_sys (row minus X_joint; negative favours the row):\n")
        w("| cell | X_count − X_joint | X_carlsson_rec − X_joint | X_joint_M − X_joint | X_joint_S (post-hoc) − X_carlsson_rec | X_joint_S (post-hoc) − X_count |")
        w("|---|---|---|---|---|---|")
        for r in ex:
            pr = r["pairs"]
            g = lambda k: _ci(pr[k], 1) if k in pr else "–"
            w(f"| {_short(r['cell'])} | "
              f"{g('X_count-X_joint|S_sys')} | {g('X_carlsson_rec-X_joint|S_sys')} | {g('X_joint_M-X_joint|S_sys')} | "
              f"{g('X_joint_S (post-hoc)-X_carlsson_rec|S_sys')} | {g('X_joint_S (post-hoc)-X_count|S_sys')} |")
        w("")
    bd = res.get("burden") or {}
    if bd:
        w("## What sets a district's headway (Spearman correlations over districts)\n")
        w("| design | districts | ρ(headway, access km) | ρ(headway, demand share) | ρ(headway, route growth per √share) | median max/min headway |")
        w("|---|---|---|---|---|---|")
        for arm, v in bd.items():
            w(f"| {arm} | {v['n_districts']} | {_f(v['rho_headway_access'])} | {_f(v['rho_headway_mass'])} | "
              f"{_f(v['rho_headway_alpha_per_sqrt_mass'])} | {_f(v['median_headway_spread_ratio'])} |")
        w("")
    an = res.get("anchor_sensitivity") or []
    if an:
        w("## Reference-anchor sensitivity of the operational I_diff\n")
        for tr in ("E", "S"):
            rows = [r for r in an if r["track"] == tr]
            for a_ in (60, 30, 120):
                xs = [r for r in rows if r["anchor_min"] == a_]
                if xs:
                    w(f"- Track {tr}, anchor {a_} min: I_diff > 0 in {sum(r['I_diff'] > 0 for r in xs)} of {len(xs)}; "
                      + ", ".join(f"{k} {v}" for k, v in Counter(r['verdict'] for r in xs).most_common()))
        w("")
    ss = res.get("search_audit_summary") or []
    if ss:
        w("## Search and menu audit summary\n")
        w(f"- {sum(r['label'] == 'search-sensitive' for r in ss)} of {len(ss)} audited (cell, seed) B−D gaps moved "
          f"by more than the 2% margin under 4× budget; search-error flags: {sum(r['search_error_flag'] for r in ss)}.")
        mf = [r for r in ss if r.get("menu_fine_minus_primary")]
        if mf:
            w(f"- Finer, wider menu changed D's objective by at most "
              f"{_f(max(abs(r['menu_fine_minus_primary']['D']) for r in mf), 3)} and B−D by at most "
              f"{_f(max(abs(r['menu_B-D_fine'] - r['B-D_primary']) for r in mf if r['menu_B-D_fine'] is not None), 3)}.")
        w("")
    bh = res.get("boundary_headways") or {}
    if bh:
        w("Designs with a headway on the menu edge (1 or 180 min): " +
          ", ".join(f"{a} {v['n']}" for a, v in sorted(bh.items())) + ".\n")
    ew = res.get("external_winners") or []
    if ew:
        w("## Which architecture is lowest on each metric (external, test scenarios)\n")
        keys = ["aggregate score", "provider cost/h", "mean passenger time", "p95 passenger time",
                "fleet", "late departures"]
        w("| cell | " + " | ".join(keys) + " |")
        w("|---|" + "---|" * len(keys))
        nick = {"X_joint": "joint", "X_carlsson_rec": "C-rec", "X_count": "C-count"}
        for r in ew:
            w(f"| {_short(r['cell'])} | " + " | ".join("/".join(nick[a] for a in r[k]) for k in keys) + " |")
        w("")
    ctl_rows = [r for r in ex if r.get("controls")] if ex else []
    if ctl_rows:
        w("## External claim-audit subset: matched controls and sensitivities (S_sys on test)\n")
        w("| cell | design | feasible | S_sys | provider/h | mean min | fleet |")
        w("|---|---|---|---|---|---|---|")
        for r in ctl_rows:
            for arm in ("X_joint", "X_carlsson_rec", "X_count"):
                t = r["test"].get(arm)
                if t:
                    w(f"| {_short(r['cell'])} | {arm} (primary) | yes | {_f(t['S_sys'], 1)} | "
                      f"{_f(t['provider_total_rate'], 1)} | {_f(60 * t['mean_total_h'], 1)} | {t['fleet']} |")
            for name, cinfo in r["controls"].items():
                t = r["test"].get("C:" + name)
                if t:
                    w(f"| {_short(r['cell'])} | control: {name} | yes | {_f(t['S_sys'], 1)} | "
                      f"{_f(t['provider_total_rate'], 1)} | {_f(60 * t['mean_total_h'], 1)} | {t['fleet']} |")
                else:
                    w(f"| {_short(r['cell'])} | control: {name} | no ({cinfo.get('reason')}) | – | – | – | – |")
            for arm, t in r["test"].items():
                if arm.startswith("S:"):
                    w(f"| {_short(r['cell'])} | sensitivity: {arm[2:]} | yes | {_f(t['S_sys'], 1)} | "
                      f"{_f(t['provider_total_rate'], 1)} | {_f(60 * t['mean_total_h'], 1)} | {t['fleet']} |")
        w("")
    fz = res.get("feasibility")
    if fz:
        s = fz["summary"]
        w("## Fleet-budget feasibility (exact, 3×3)\n")
        w(f"{s['combinations']} combinations: joint-only feasible {s['joint_only']}, both {s['both']}, none {s['none']}; "
          f"reference partition needs timing differentiation to be feasible in {s['reference_needs_timing_differentiation']}. "
          f"Scope: {s['scope']}.\n")
    cov = res.get("coverage")
    if cov:
        w("## Coverage audit of the interval procedures\n")
        w("| case | quantity | coverage | MC s.e. | mean width |")
        w("|---|---|---|---|---|")
        for c in cov:
            for k, v in c["results"].items():
                w(f"| {c['case']} | {k} | {_f(v['coverage'], 3)} | {_f(v['mc_se'], 3)} | {_f(v['mean_width'], 3)} |")
        w("")
    return "\n".join(L)
