#!/usr/bin/env python3
"""Read the controlled 2x2 and report it under BOTH objectives, plus their disagreement.

The decomposition is reported twice because the two columns answer different
questions and, on Pittsburgh, they do not agree:

  design objective   the per-rider minimax over districts that the model
                     actually optimises, on BHH-approximated tours.  Restricting
                     to one shared headway can only RAISE it, so the ablation's
                     nesting is guaranteed here and a violation would be a bug.

  simulated cost     what the shared evaluator measures after sampling demand
                     and running the design.  Nothing guarantees nesting here,
                     and empirically it inverts.

That gap is worth more than the lever percentages.  Every "best design" in this
project is chosen by the first and reported through the second; if they rank
designs differently, a method can look good partly because its own objective
happens to agree with the evaluator.
"""
import argparse
import json
import statistics as st
import sys

CELLS = [("balanced", "one", "Z00"), ("balanced", "per", "Z01"),
         ("costaware", "one", "Z10"), ("costaware", "per", "Z11")]


def _spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--drop-identical", action="store_true", default=True,
                    help="drop cells where both territory rules found the same "
                         "partition (the spatial lever is zero by construction "
                         "there, not by measurement)")
    args = ap.parse_args()

    rows = json.load(open(args.path))
    if not rows:
        print("no cells")
        return 1

    kept, identical = [], 0
    for r in rows:
        same = abs(r["balanced_per"]["design_obj"]
                   - r["costaware_per"]["design_obj"]) < 1e-9
        if same and args.drop_identical:
            identical += 1
            continue
        kept.append(r)

    print(f"{len(rows)} (Lambda, wr, K) cells; {identical} dropped where both "
          f"territory rules\nfound the SAME partition (spatial lever zero by "
          f"construction); {len(kept)} kept\n")

    for label, key in (("DESIGN objective (what the model optimises)", "design_obj"),
                       ("SIMULATED aggregate cost (what the evaluator measures)", "agg")):
        sv, tv, jv, iv, nest = [], [], [], [], 0
        for r in kept:
            Z00 = r["balanced_one"][key]; Z01 = r["balanced_per"][key]
            Z10 = r["costaware_one"][key]; Z11 = r["costaware_per"][key]
            if Z01 <= Z00 + 1e-9 and Z11 <= Z10 + 1e-9:
                nest += 1
            s_, t_, j_ = Z00 - Z10, Z00 - Z01, Z00 - Z11
            sv.append(100 * s_ / Z00); tv.append(100 * t_ / Z00)
            jv.append(100 * j_ / Z00); iv.append(100 * (j_ - s_ - t_) / Z00)
        print(f"{label}")
        print(f"  redrawing territories alone    {st.median(sv):+7.2f}%")
        print(f"  differentiating headways alone {st.median(tv):+7.2f}%")
        print(f"  both (the joint method)        {st.median(jv):+7.2f}%")
        print(f"  INTERACTION                    {st.median(iv):+7.2f}%   "
              f"(positive in {sum(1 for x in iv if x > 0)}/{len(iv)})")
        print(f"  restriction never beat its relaxation: {nest}/{len(kept)} cells"
              f"{'  <- as it must be' if key == 'design_obj' else '  <- not guaranteed'}")
        print()

    d, a = [], []
    for r in kept:
        for arm, pol, _ in CELLS:
            d.append(r[f"{arm}_{pol}"]["design_obj"])
            a.append(r[f"{arm}_{pol}"]["agg"])
    rho = _spearman(d, a)
    print(f"DISAGREEMENT between the two objectives, over {len(d)} designs")
    print(f"  Spearman rank correlation: {rho:+.3f}")
    if rho < 0.5:
        print("  The model's objective is a weak guide to simulated performance.\n"
              "  Any 'best design' selected on it and reported through the\n"
              "  simulator inherits that gap -- the four-city comparison too.")

    agree = sum(1 for r in kept
                if min(CELLS, key=lambda c: r[f"{c[0]}_{c[1]}"]["design_obj"])[2]
                == min(CELLS, key=lambda c: r[f"{c[0]}_{c[1]}"]["agg"])[2])
    print(f"  the two objectives pick the same best cell in {agree}/{len(kept)} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
