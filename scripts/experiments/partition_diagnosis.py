#!/usr/bin/env python3
"""What does a joint partition equalize, if not demand mass?

The claim is that a territory should be designed to balance the time-adjusted
BURDEN of serving demand rather than demand itself.  That predicts a two-sided
signature, and only the two-sided version is falsifiable:

    joint partition     districts UNEQUAL in demand mass, EQUAL in cost
    classic districting districts EQUAL in demand mass,   UNEQUAL in cost

Reporting only the first half is much weaker than it looks.  "Unconstrained
optimisation did not happen to balance mass" is not evidence that it balanced
something else -- and quoting it against a balanced baseline is worse than
weak, because that baseline is CONSTRAINED to hold mass within its tolerance,
so its spread is whatever tolerance was passed rather than something the method
discovered.  The cost column is the half that carries the claim.

Reads the designs the sweep persists.  ``district_diagnostics`` carries, per
district, the cost the objective actually saw plus the channels it flows
through: alpha_i (robust route-growth, i.e. routing difficulty) and K_i
(linehaul / access).

Usage:
  python scripts/experiments/partition_diagnosis.py results/baseline_clouds/ablation_pgh
"""
import argparse
import glob
import json
import os
import statistics as st
import sys
from collections import Counter

JOINT = ("Joint-Nom", "Joint-DRO")
BALANCED = ("Balanced-Partition",)


def _spread(values):
    v = [x for x in values if x is not None]
    if len(v) < 2 or max(v) <= 0:
        return None
    return (max(v) - min(v)) / max(v)


def _rows(root):
    for path in sorted(glob.glob(os.path.join(root, "**", "setting_*.json"),
                                 recursive=True)):
        try:
            doc = json.load(open(path))
        except (OSError, ValueError):
            continue
        row = doc.get("row") or {}
        des = doc.get("design") or {}
        name = row.get("baseline")
        arm = "joint" if name in JOINT else ("balanced" if name in BALANCED else None)
        if arm is None or not des.get("district_diagnostics"):
            continue
        diag = des["district_diagnostics"]
        b2r = des.get("block_to_root") or {}
        # Demand mass is not stored per district; block COUNT is the available
        # proxy and is reported as such rather than dressed up as mass.
        sizes = Counter(b2r.values())
        yield {
            "arm": arm, "name": name,
            "L": row.get("Lambda"), "wr": row.get("wr"),
            "cost": _spread([d.get("cost") for d in diag.values()]),
            "alpha": _spread([d.get("alpha_i") for d in diag.values()]),
            "K": _spread([d.get("K_i") for d in diag.values()]),
            "mass": _spread([d.get("mass") for d in diag.values()
                              if d.get("mass")]) or None,
            "blocks": _spread([sizes.get(r) for r in diag]) if sizes else None,
            "C": _spread(list((des.get("dispatch_intervals") or {}).values())),
            "n": len(diag),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    args = ap.parse_args()

    rows = list(_rows(args.root))
    if not rows:
        print(f"no persisted designs with district diagnostics under {args.root}\n"
              f"(re-run the sweep -- older artifacts stored scalar costs only)")
        return 1

    print(f"\nWithin-design spread, (max-min)/max across districts "
          f"({len(rows)} designs)\n")
    print(f"  {'arm':<10}{'n':>4}{'cost':>9}{'mass':>8}{'alpha_i':>9}"
          f"{'K_i':>8}{'blocks':>9}{'C_i':>8}")
    for arm in ("joint", "balanced"):
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        def med(k):
            v = [r[k] for r in sub if r[k] is not None]
            return f"{st.median(v):.1%}" if v else "--"
        n = st.median([r["n"] for r in sub])
        print(f"  {arm:<10}{n:>4.0f}{med('cost'):>9}{med('mass'):>8}"
              f"{med('alpha'):>9}{med('K'):>8}{med('blocks'):>9}{med('C'):>8}")

    j = [r for r in rows if r["arm"] == "joint"]
    b = [r for r in rows if r["arm"] == "balanced"]
    print()
    if j:
        cj = [r["cost"] for r in j if r["cost"] is not None]
        if cj:
            m = st.median(cj)
            print(f"  Joint districts differ in COST by {m:.1%} (median).")
            if m < 0.10:
                print("  -> Consistent with the claim: the objective is a minimax "
                      "over districts,\n     and it is equalising the burden.")
            else:
                print("  -> NOT equalised. The objective is a minimax over "
                      "districts, so this is\n     either an unconverged search "
                      "or evidence against the framing. Either way\n     "
                      "'balances the time-adjusted burden' does not yet hold here.")
    if j and b:
        cj = [r["cost"] for r in j if r["cost"] is not None]
        cb = [r["cost"] for r in b if r["cost"] is not None]
        if cj and cb:
            print(f"\n  cost spread   joint {st.median(cj):.1%}   "
                  f"balanced {st.median(cb):.1%}")
            print("  Both arms are UNCONSTRAINED in cost, so this comparison is "
                  "informative --\n  unlike the demand-mass one, where the "
                  "balanced arm is held to its tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
