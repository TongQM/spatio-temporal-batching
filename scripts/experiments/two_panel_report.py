#!/usr/bin/env python3
"""Score the partition sweep under BOTH selection rules, city by city.

Why two panels.  The sweep picks each method's design by aggregate cost --
``provider_cost + wr * user_time * Lambda`` -- which is what a provider actually
pays and the right standard for comparing methods that were never designed
against a common objective.  It is not the objective our model solves:
``equ:detailobjective`` weights user cost per rider, and Section 2 defends that
as fairness rather than as a normalisation to be undone.

Those two rules want different designs.  As Lambda grows the aggregate rule
weights user time by a further factor of the district arrival rate, so it wants
a much shorter interval than the per-rider rule does.  Joint's interval comes
from the per-rider objective; Spatial-only's comes off a ``T_fixed`` grid that
the harness selects from *using the aggregate rule*.  Scored on aggregate cost,
Spatial-only is therefore optimising the scoring function while Joint is not.
Reporting one panel would either flatter Joint (per-rider only) or penalise it
for an objective it never claimed (aggregate only).  So: report both, and say
which is which.

Reads the per-setting JSONs written by baseline_cloud_sweep.py.  The aggregate
panel uses the winner each cell already recorded.  The per-rider panel re-scores
that cell's full candidate grid, which the sweep now keeps, so no design is
re-solved.  Cells whose rows predate candidate recording are reported as missing
rather than silently scored on the aggregate winner.

Usage:
  python scripts/experiments/two_panel_report.py results/baseline_clouds/cities_twopanel
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

# Display name -> short label. Anything not listed is reported under its own
# name rather than dropped, so a newly added baseline cannot vanish from the
# table by being unrecognised.
SHORT = {
    "Joint-Nom": "Joint-Nom",
    "Joint-DRO": "Joint-DRO",
    "Spatial-only (Carlsson)": "Spatial-only",
    "Temporal-only (Liu)": "Temporal-only",
}
JOINT = ("Joint-Nom", "Joint-DRO")
# The claim in the introduction is specifically about the ONE-SIDED designs: a
# method that optimises the partition with the interval fixed, and one that
# optimises the interval with the districts fixed.  OD, VCC and the fixed-route
# families are corner modes and belong to a different sentence, so a corner mode
# undercutting Joint on cost must not be scored here as "the one-sided design
# won".  Any other baseline present is printed for context and excluded from the
# verdict.
ONE_SIDED = ("Spatial-only", "Temporal-only", "Joint-CommonC")

# The INTERNAL spatial-only: our partition, our objective, our evaluator, with
# the temporal decision restricted to a single headway shared by every district.
# Carlsson's method answers a different question -- it fixes its interval off an
# exogenous grid AND differs from us in its other assumptions, so a gap against
# it confounds "fixing the interval costs you something" with "their model is
# not ours".  This row separates them, and it is the stronger benchmark: it
# optimises the partition and the best common headway, where Carlsson takes his
# headway as given.  Derived from the candidate grid, so it costs no extra
# compute and is guaranteed to come from the same designs.
INTERNAL_SPATIAL = "Joint-CommonC"


def _internal_spatial_only(rows):
    """Best common-interval design among a joint method's own candidates.

    Returns a row in the same shape as a real one, or None when the sweep was
    run without --common_interval_grid.
    """
    best = None
    for row in rows:
        for c in (row.get("selection_candidates") or []):
            if not c.get("capacity_feasible", True):
                continue
            ctl = c.get("controls") or {}
            if ctl.get("policy") != "common":
                continue
            if best is None or c["aggregate_cost"] < best[0]["aggregate_cost"]:
                best = (c, row)
    if best is None:
        return None
    c, src = best
    out = dict(src)
    out["baseline"] = INTERNAL_SPATIAL
    out["Provider cost"] = c["provider_cost"]
    out["User Total (h)"] = c["user_time_h"]
    out["Wait (h)"] = c.get("wait_h", 0.0)
    out["In-vehicle (h)"] = c.get("invehicle_h", 0.0)
    out["Walk (h)"] = c.get("walk_h", 0.0)
    out["Total travel"] = c.get("total_travel", 0.0)
    out["Raw fleet"] = c.get("raw_fleet")
    out["Dispatch interval (h)"] = c.get("T_h")
    out["capacity_infeasible"] = False
    out["design_failed"] = None
    # Its own grid is the common-interval candidates, so the per-rider panel can
    # re-score it under the other rule rather than reporting it as missing.
    out["selection_candidates"] = [
        x for r in rows for x in (r.get("selection_candidates") or [])
        if (x.get("controls") or {}).get("policy") == "common"
    ]
    return out


def _load_city(city_dir):
    """(Lambda, wr) -> {method: row}, from one city's setting JSONs.

    Rows written before the sweep recorded ``capacity_infeasible`` are repaired
    here rather than trusted.  In those runs the ONLY code path that returns a
    row without a candidate grid is the capacity fallback -- the branch taken
    when the screen rejected every combo, so the row is the least-overloaded
    infeasible design and not a service.  If any row from a service recorded a
    grid, that run had recording on, and a sibling row missing one came through
    that fallback.  Left uncorrected this reads as an ordinary result: four of
    Chicago's nine Joint-Nom cells were infeasible designs, one of them scored
    as a win, and the launcher's ``tail -10`` had discarded the warnings.
    """
    by_service = {}
    # Recursive: the partition sweep writes <city>/<service>/setting_NN.json,
    # while the corner-mode runs are launched one process per (city, service)
    # and write <city>/_corner_<svc>/<service>/setting_NN.json so their
    # experiment.json and aggregate files cannot collide. Both layouts end in
    # <service>/setting_NN.json, which is what the grouping below needs.
    for path in sorted(glob.glob(os.path.join(city_dir, "**", "setting_*.json"),
                                 recursive=True)):
        try:
            row = (json.load(open(path)) or {}).get("row") or {}
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  [skip] {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if not row:
            continue
        by_service.setdefault(os.path.basename(os.path.dirname(path)), []).append(row)

    cells = {}
    for service, rows in by_service.items():
        records_grids = any(r.get("selection_candidates") for r in rows)
        for row in rows:
            if "capacity_infeasible" not in row:
                row["capacity_infeasible"] = bool(
                    records_grids and not row.get("selection_candidates"))
                if row["capacity_infeasible"]:
                    print(f"  [legacy] {service} L={row['Lambda']:g} wr={row['wr']:g}: "
                          f"no candidate grid in a run that records them -- this row "
                          f"came from the capacity fallback and is INFEASIBLE",
                          file=sys.stderr)
            name = SHORT.get(row.get("baseline"), row.get("baseline"))
            cells.setdefault((row["Lambda"], row["wr"]), {})[name] = row

    # Synthesize the internal spatial-only from each joint method's own grid.
    for service, rows in by_service.items():
        joint_rows = [r for r in rows if r.get("baseline") in JOINT]
        if not joint_rows:
            continue
        by_cell = {}
        for r in joint_rows:
            by_cell.setdefault((r["Lambda"], r["wr"]), []).append(r)
        for cell_key, rs in by_cell.items():
            derived = _internal_spatial_only(rs)
            if derived is None:
                continue
            slot = cells.setdefault(cell_key, {})
            prev = slot.get(INTERNAL_SPATIAL)
            if prev is None or derived["Provider cost"] + derived["User Total (h)"] < \
                    prev["Provider cost"] + prev["User Total (h)"]:
                slot[INTERNAL_SPATIAL] = derived
    return cells


def _not_a_service(row):
    """True when this row is a failure the panel must not rank.

    Two ways a row can look like a result and not be one.  The capacity screen
    can reject every combo, leaving the least-overloaded infeasible design.  Or
    the method can fail to produce a design at all: FRDetour falls back to a
    ServiceDesign with no routes when Benders returns nothing, and evaluating
    that gives zero fleet, zero travel and zero wait -- a free, instant,
    perfect service, which sorts to the top of the panel.  It did: Multi-FR led
    six of LA's and Manhattan's aggregate cells at wr=10 with a score of 0.0.

    Rows written before ``design_failed`` was recorded are caught by the same
    outcome test the sweep now applies, so old artifacts do not need re-running.
    """
    if row.get("capacity_infeasible"):
        return True
    if row.get("design_failed"):
        return True
    no_fleet = not (row.get("Raw fleet") or 0)
    no_travel = abs(row.get("Total travel") or 0.0) < 1e-12
    return bool(no_fleet and no_travel)


def _aggregate_point(row, Lambda, wr):
    """The design this cell already selected, and its aggregate cost.

    A row the capacity screen rejected outright is NOT a result: it is the
    least-overloaded design in a grid where nothing fit in the vehicle. It is
    returned marked rather than dropped, so the panel can say the cell has no
    feasible design instead of quietly comparing the rest.
    """
    prov, user = row["Provider cost"], row["User Total (h)"]
    return dict(provider=prov, user=user, fleet=row.get("Raw fleet"),
                T=row.get("Dispatch interval (h)"),
                cost=prov + wr * user * Lambda,
                infeasible=_not_a_service(row))


def _per_rider_point(row, wr):
    """Re-score this cell's feasible candidates under the paper's own rule.

    Only candidates that fit the vehicle are eligible, matching how the
    aggregate winner was chosen. Rows written before candidates were recorded
    return None and the panel reports them as unscored -- an absent panel is
    honest, one silently filled with the aggregate winner is not.
    """
    cands = row.get("selection_candidates")
    if not cands:
        return None
    # Older rows have no per-candidate flag; treat those as feasible, since for
    # them the list only ever held screened-in combos.
    ok = [c for c in cands if c.get("capacity_feasible", True)]
    if not ok:
        return dict(provider=row["Provider cost"], user=row["User Total (h)"],
                    fleet=row.get("Raw fleet"), T=row.get("Dispatch interval (h)"),
                    cost=float("inf"), infeasible=True)
    best = min(ok, key=lambda c: c["provider_cost"] + wr * c["user_time_h"])
    return dict(provider=best["provider_cost"], user=best["user_time_h"],
                fleet=best.get("raw_fleet"), T=best.get("T_h"),
                cost=best["provider_cost"] + wr * best["user_time_h"],
                infeasible=_not_a_service(row))


def _rank(pts):
    """Sort key: cheapest first, but never a non-service above a service.

    A failed design costs 0.0 and an infeasible one is not comparable, so
    sorting on cost alone puts them at the top of the table.
    """
    return lambda name: (bool(pts[name].get("infeasible")), pts[name]["cost"])


def _panel(cells, pick, title, note):
    """Print one panel and return (wins, losses, ties, provider ratios)."""
    print(f"\n{'=' * 96}\n{title}\n{note}\n{'=' * 96}")
    print(f"{'L':>5}{'wr':>5}  {'method':<14}{'prov':>9}{'user h':>9}{'V':>4}"
          f"{'T':>7}{'score':>11}   verdict")
    wins = losses = ties = 0
    ratios = []
    missing = 0
    infeasible_cells = 0
    for key in sorted(cells):
        Lambda, wr = key
        pts = {}
        for name, row in cells[key].items():
            p = pick(row, Lambda, wr)
            if p is not None:
                pts[name] = p
        if not pts:
            missing += 1
            continue
        one_sided = [n for n in pts if n in ONE_SIDED]
        joints = [n for n in pts if n in JOINT]
        if not joints or not one_sided:
            print(f"{Lambda:>5.0f}{wr:>5.0f}  (incomplete cell: "
                  f"{', '.join(sorted(pts)) or 'nothing'})")
            missing += 1
            continue
        # An infeasible design cannot win a cell, and cannot lose one either --
        # it was never a candidate service. Excluded from the verdict, printed
        # marked so the cell does not look like it had one fewer method.
        feas_j = [n for n in joints if not pts[n].get("infeasible")]
        feas_o = [n for n in one_sided if not pts[n].get("infeasible")]
        if not feas_j or not feas_o:
            for name in sorted(pts, key=_rank(pts)):
                p = pts[name]
                tag = " NOT A SERVICE" if p.get("infeasible") else ""
                print(f"{Lambda:>5.0f}{wr:>5.0f}  {name:<14}{p['provider']:>9.2f}"
                      f"{p['user']:>9.4f}{str(p['fleet']):>4}{p['T'] or 0:>7.3f}"
                      f"{p['cost']:>11.1f}{tag}")
            side = "joint" if not feas_j else "one-sided"
            print(f"{'':>10}  -> NOT SCORED: no feasible {side} design "
                  f"(vehicle capacity or return time)\n")
            infeasible_cells += 1
            continue
        best_joint = min(feas_j, key=lambda n: pts[n]["cost"])
        best_other = min(feas_o, key=lambda n: pts[n]["cost"])
        if pts[best_joint]["cost"] < pts[best_other]["cost"]:
            verdict, sym = "joint", "WIN "
            wins += 1
        elif pts[best_joint]["cost"] > pts[best_other]["cost"]:
            verdict, sym = best_other, "LOSS"
            losses += 1
        else:
            verdict, sym = "tie", "TIE "
            ties += 1
        ratios.append(pts[best_joint]["provider"] / max(pts[best_other]["provider"], 1e-12))
        for name in sorted(pts, key=_rank(pts)):
            p = pts[name]
            if pts[name].get("infeasible"):
                # Over capacity, or no design at all. Either way not a service,
                # and sorted to the bottom: a failed design costs 0.0 and would
                # otherwise head the table.
                star = " X"
            elif name in (best_joint, best_other):
                star = " *"
            elif name not in JOINT and name not in ONE_SIDED:
                star = " c"   # corner mode: shown for context, not in the verdict
            else:
                star = "  "
            print(f"{Lambda:>5.0f}{wr:>5.0f}  {name:<14}{p['provider']:>9.2f}"
                  f"{p['user']:>9.4f}{str(p['fleet']):>4}{p['T'] or 0:>7.3f}"
                  f"{p['cost']:>11.1f}{star}")
        print(f"{'':>10}  -> {sym} best joint {best_joint} vs best one-sided {best_other}"
              f" ({verdict})\n")
    if missing:
        print(f"  [{missing} cell(s) had no candidate grid recorded]")
    if infeasible_cells:
        print(f"  [{infeasible_cells} cell(s) not scored: no feasible design on "
              f"one side, by vehicle capacity or return time]")
    return wins, losses, ties, ratios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding one subdirectory per city")
    ap.add_argument("--out", default=None, help="write the summary as JSON here")
    args = ap.parse_args()

    cities = [d for d in sorted(os.listdir(args.root))
              if os.path.isdir(os.path.join(args.root, d))]
    if not cities:
        sys.exit(f"no city directories under {args.root}")

    summary = {}
    for city in cities:
        cells = _load_city(os.path.join(args.root, city))
        if not cells:
            print(f"\n### {city}: no settings yet")
            continue
        print(f"\n\n{'#' * 96}\n### {city}   ({len(cells)} regime cells)\n{'#' * 96}")
        aw, al, at, ar = _panel(
            cells, _aggregate_point,
            f"{city}: AGGREGATE panel -- provider + wr * user_time * Lambda",
            "What a provider pays. The cross-method standard; NOT the objective "
            "our model solves.")
        pw, pl, pt, pr = _panel(
            cells, lambda row, L, wr: _per_rider_point(row, wr),
            f"{city}: PER-RIDER panel -- provider + wr * user_time",
            "The paper's own objective (equ:detailobjective), re-scored over each "
            "method's recorded grid.")
        summary[city] = {
            "aggregate": {"joint_wins": aw, "joint_losses": al, "ties": at,
                          "provider_ratio_median": st.median(ar) if ar else None,
                          "provider_ratio_min": min(ar) if ar else None,
                          "provider_ratio_max": max(ar) if ar else None},
            "per_rider": {"joint_wins": pw, "joint_losses": pl, "ties": pt,
                          "provider_ratio_median": st.median(pr) if pr else None,
                          "provider_ratio_min": min(pr) if pr else None,
                          "provider_ratio_max": max(pr) if pr else None},
        }

    print(f"\n\n{'#' * 96}\n### SUMMARY across cities\n{'#' * 96}")
    print(f"{'city':<14}{'agg W-L-T':>12}{'agg prov ratio':>18}"
          f"{'rider W-L-T':>14}{'rider prov ratio':>19}")
    tot = {"agg_w": 0, "agg_l": 0, "agg_t": 0, "pr_w": 0, "pr_l": 0, "pr_t": 0}
    for city, s in summary.items():
        a, p = s["aggregate"], s["per_rider"]
        tot["agg_w"] += a["joint_wins"]; tot["agg_l"] += a["joint_losses"]
        tot["agg_t"] += a["ties"]
        tot["pr_w"] += p["joint_wins"]; tot["pr_l"] += p["joint_losses"]
        tot["pr_t"] += p["ties"]
        am = a["provider_ratio_median"]; pm = p["provider_ratio_median"]
        agg_wlt = f"{a['joint_wins']}-{a['joint_losses']}-{a['ties']}"
        pr_wlt = f"{p['joint_wins']}-{p['joint_losses']}-{p['ties']}"
        print(f"{city:<14}{agg_wlt:>12}"
              f"{(f'{am:.2f}' if am is not None else '-'):>18}"
              f"{pr_wlt:>14}"
              f"{(f'{pm:.2f}' if pm is not None else '-'):>19}")
    n_agg = tot["agg_w"] + tot["agg_l"] + tot["agg_t"]
    n_pr = tot["pr_w"] + tot["pr_l"] + tot["pr_t"]
    print(f"\nAggregate rule: joint beats both one-sided designs in "
          f"{tot['agg_w']} of {n_agg} cells.")
    print(f"Per-rider rule: joint beats both one-sided designs in "
          f"{tot['pr_w']} of {n_pr} cells.")

    if args.out:
        json.dump(summary, open(args.out, "w"), indent=2)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
