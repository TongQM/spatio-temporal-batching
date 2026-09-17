#!/usr/bin/env python3
"""Decompose the joint design's value into spatial, temporal, and interaction.

The joint model makes two decisions and has only ever been credited for both at
once.  Measuring against an external one-sided method confounds them: a
spatial-only design fixes its headway to a value someone else chose, so a gap
could mean "differentiating the interval is valuable" or merely "their headway
was badly chosen".  The comparison cannot tell those apart.

Every cell here is a RESTRICTION of the same model -- same objective, same
uncertainty set, same evaluator, same demand draws, same fleet rule, same depot
routine, same interval solve -- so a difference between two cells is the
restriction and nothing else.

                        common C-bar        district-specific C_i
  classic districting      Z00                    Z01
  joint partition          Z10                    Z11

  spatial value      = Z00 - Z10     (optimizing the partition)
  temporal value     = Z00 - Z01     (differentiating the interval)
  joint value        = Z00 - Z11     (both)
  INTERACTION        = joint - (spatial + temporal)

A positive interaction says the levers are worth more together than apart --
the answer to "is this merely combining two known components?".

Needs a sweep run with --common_interval_grid, and both `joint_nom` and
`balanced` in --services.  With only the joint arm it reports the temporal
lever alone.

Usage:
  python scripts/experiments/policy_ablation.py results/baseline_clouds/<root>
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

# The 2x2's four cells, each a separately OPTIMISED policy rather than one
# design restricted after the fact:
#
#                       one shared headway      per-district headways
#   balanced territories      Z00                     Z01
#   cost-aware territories    Z10                     Z11  = the joint method
#
# "Joint" names Z11 only -- both decisions made together. Z10 is cost-aware
# territories chosen UNDER a uniform-headway policy, which is a coherent
# operator position (redraw boundaries, publish one service standard) and not a
# contradiction.
CELL = {
    "Balanced-OneHeadway":    ("balanced", "one"),
    "Balanced-PerDistrict":   ("balanced", "per"),
    "CostAware-OneHeadway":   ("costaware", "one"),
    "CostAware-PerDistrict":  ("costaware", "per"),
    # pre-rename artifacts
    "Joint-Nom":              ("costaware", "per"),
    "Joint-DRO":              ("costaware", "per"),
    "Balanced-Partition":     ("balanced", "per"),
}


def _controls(cand):
    """Controls, from either the current shape or a pre-`controls` artifact."""
    c = cand.get("controls")
    if isinstance(c, dict) and c:
        return c
    return {k: cand[k] for k in ("K", "t_multiplier") if k in cand}


def _load(root):
    """(city, Lambda, wr) -> {'joint'|'balanced': [candidates]}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "**", "setting_*.json"),
                                 recursive=True)):
        try:
            doc = json.load(open(path))
        except (OSError, ValueError):
            continue
        row = doc.get("row") or {}
        cell = CELL.get(row.get("baseline"))
        if cell is None:
            continue
        cands = row.get("selection_candidates")
        if not cands:
            continue
        # Layouts differ: a single-city run writes <root>/<service>/setting_NN,
        # a multi-city one writes <root>/<city>/<service>/setting_NN, and the
        # corner runs add a level. Taking the first segment blindly made the
        # SERVICE the city, so the two arms of the ablation landed in different
        # cells and every one reported as incomplete.
        parts = os.path.relpath(path, root).split(os.sep)
        city = parts[0] if len(parts) >= 3 else "(root)"
        slot = out.setdefault((city, row["Lambda"], row["wr"]), {})
        slot.setdefault(cell, []).extend(cands)
    return out


def _best(cands, key, policy):
    """Cheapest feasible candidate under one policy, plus how it was screened.

    Returns (best, n_generated, n_feasible, spread).  Generated and feasible are
    kept apart deliberately.  A difference in GENERATED count is a search-budget
    artifact and invalidates the comparison.  A difference in FEASIBLE count is a
    result: it means one policy runs out of capacity-feasible designs where the
    other does not, which is the restriction failing rather than being expensive.
    """
    sub = [c for c in cands if _controls(c).get("policy", "hetero") == policy]
    ok = [c for c in sub if c.get("capacity_feasible", True)]
    if not ok:
        return None, len(sub), 0, 0.0
    spread = max((float(c.get("interval_spread") or 0.0) for c in ok), default=0.0)
    return min(c[key] for c in ok), len(sub), len(ok), spread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--rule", choices=["aggregate", "per_rider"], default="aggregate")
    args = ap.parse_args()
    keyname = "aggregate_cost" if args.rule == "aggregate" else "per_rider_cost"

    cells = _load(args.root)
    if not cells:
        print(f"no partition candidate grids under {args.root}")
        return 1

    rows = []
    for (city, L, wr), slots in sorted(cells.items()):
        z = {}
        for key, cands in slots.items():
            ok = [c for c in cands if c.get("capacity_feasible", True)]
            if ok:
                z[key] = min(c[keyname] for c in ok)
        rows.append((city, L, wr, z))

    print(f"\n2x2 POLICY ABLATION ({args.rule} rule, {len(rows)} cells)")
    print("  territories: balanced (Hess) vs cost-aware (our objective)")
    print("  headways:    one shared vs per-district")
    print(f"\n  {'city':<11}{'L':>5}{'wr':>4}{'Z00':>9}{'Z01':>9}{'Z10':>9}{'Z11':>9}"
          f"{'territory':>11}{'headway':>9}{'inter':>8}")

    sv, tv, jv, iv = [], [], [], []
    for city, L, wr, z in rows:
        Z00 = z.get(("balanced", "one"))
        Z01 = z.get(("balanced", "per"))
        Z10 = z.get(("costaware", "one"))
        Z11 = z.get(("costaware", "per"))
        if None in (Z00, Z01, Z10, Z11):
            have = ", ".join(sorted(f"{a}/{b}" for a, b in z))
            print(f"  {city:<11}{L:>5.0f}{wr:>4.0f}   incomplete -- have: {have or 'nothing'}")
            continue
        s_, t_, j_ = Z00 - Z10, Z00 - Z01, Z00 - Z11
        i_ = j_ - s_ - t_
        sv.append(100 * s_ / Z00); tv.append(100 * t_ / Z00)
        jv.append(100 * j_ / Z00); iv.append(100 * i_ / Z00)
        print(f"  {city:<11}{L:>5.0f}{wr:>4.0f}{Z00:>9.1f}{Z01:>9.1f}{Z10:>9.1f}"
              f"{Z11:>9.1f}{s_:>11.1f}{t_:>9.1f}{i_:>8.1f}")

    if jv:
        print(f"\n  medians as % of Z00 (balanced territories, one headway):")
        print(f"    redrawing territories alone   {st.median(sv):+7.2f}")
        print(f"    differentiating headways alone{st.median(tv):+7.2f}")
        print(f"    both (the joint method)       {st.median(jv):+7.2f}")
        print(f"    INTERACTION                   {st.median(iv):+7.2f}")
        pos = sum(1 for x in iv if x > 0)
        print(f"  interaction positive in {pos}/{len(iv)} cells")
    warn_budget = 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
