#!/usr/bin/env python3
"""Assert a sweep's rows are internally consistent, before anyone reads them.

Points at any directory that ``baseline_cloud_sweep.py`` wrote -- a smoke run,
a partial city, a finished four-city tree -- and checks the invariants that
every defect this project has hit so far would have broken:

  * a service that was asked for but produced no rows (a crash swallowed by the
    per-service try/except, which the log's tail scrolls past),
  * a winner whose design violates the capacity chance constraint, which used to
    be scored as a result,
  * a user-time or cost total that disagrees with its own components,
  * a fleet of zero, or a wait outside ``(0, horizon]``,
  * a missing ``selection_candidates`` grid, without which the per-rider panel
    silently reports the cell as missing,
  * a candidate grid so small the cell is a best-of-3 against a best-of-17 --
    the search-budget asymmetry, which is invisible in the numbers themselves.

None of this checks whether the ANSWER is right.  It checks that the rows mean
what the report will assume they mean.  Exit status is 1 if any check fails, so
a launcher can gate a long run on a short one.

Usage:
  python scripts/experiments/check_sweep_sanity.py results/baseline_clouds/smoke
  python scripts/experiments/check_sweep_sanity.py results/... --expect-services 8
"""
import argparse
import glob
import json
import os
import sys

# A cell's candidate grid smaller than this is reported: it is not wrong on its
# own -- a corner mode legitimately has one design -- but it is how every
# search-budget asymmetry in this project has looked from the outside.
THIN_GRID = 3

# Modes with no interval to search: one design per cell is their correct shape.
CORNER = ("OD", "Multi-FR", "Multi-FR-Detour")


def _rows(root):
    for path in sorted(glob.glob(os.path.join(root, "**", "setting_*.json"),
                                 recursive=True)):
        try:
            with open(path) as fh:
                doc = json.load(fh)
        except (OSError, ValueError) as exc:
            yield path, None, None, f"unreadable: {exc}"
            continue
        yield path, doc.get("row") or {}, doc.get("experiment") or {}, None


def check(root, expect_services=None, max_wait_h=None):
    problems = []
    notes = []
    seen = {}
    grids_by_service = {}
    n = 0

    for path, row, exp, err in _rows(root):
        rel = os.path.relpath(path, root)
        if err:
            problems.append(f"{rel}: {err}")
            continue
        n += 1
        name = row.get("baseline", "?")
        seen.setdefault(name, 0)
        seen[name] += 1

        horizon = max_wait_h or exp.get("horizon_h") or 6.0

        def num(key):
            v = row.get(key)
            return v if isinstance(v, (int, float)) else None

        wait, inveh = num("Wait (h)"), num("In-vehicle (h)")
        walk, total_u = num("Walk (h)"), num("User Total (h)")
        prov, user, tot = num("Provider cost"), num("User cost"), num("Total cost")
        raw_fleet = num("Raw fleet")

        for key in ("Wait (h)", "In-vehicle (h)", "Walk (h)", "User Total (h)",
                    "Provider cost", "User cost", "Total cost", "Raw fleet"):
            v = row.get(key)
            if v is None:
                problems.append(f"{rel}: {name}: missing {key}")
            elif isinstance(v, float) and v != v:
                problems.append(f"{rel}: {name}: {key} is NaN")

        if row.get("capacity_infeasible"):
            # Name the constraint that failed. One flag covers both, because
            # every consumer already excludes on it, so the reason is what
            # tells a reader which one bound.
            why = {"return_time": "its fixed fleet cannot return in time",
                   "capacity": "a batch does not fit the vehicle",
                   "capacity_and_return_time":
                       "no interval both fits the vehicle and lets it return "
                       "in time"}.get(
                row.get("infeasible_reason"), "it violates a feasibility screen")
            problems.append(
                f"{rel}: {name}: winner is infeasible ({why}); an infeasible "
                f"design is being scored as a result")

        if None not in (wait, inveh, walk, total_u):
            if abs((wait + inveh + walk) - total_u) > 1e-6:
                problems.append(
                    f"{rel}: {name}: User Total {total_u:.6f} != "
                    f"wait+invehicle+walk {wait + inveh + walk:.6f}")
        if None not in (prov, user, tot):
            if abs((prov + user) - tot) > 1e-6:
                problems.append(
                    f"{rel}: {name}: Total cost {tot:.6f} != "
                    f"provider+user {prov + user:.6f}")

        if wait is not None:
            # A batched service's wait is about T/2 by construction, so a method
            # whose own headway is longer than the horizon is not backed up --
            # it just dispatches rarely, and comparing it to the horizon alone
            # reports a short smoke horizon as a defect. The pathology worth
            # catching is a wait that runs away RELATIVE to the headway.
            T = num("Dispatch interval (h)") or 0.0
            bound = max(horizon, 1.5 * T)
            if wait < 0:
                problems.append(f"{rel}: {name}: negative wait {wait}")
            elif wait > bound:
                problems.append(
                    f"{rel}: {name}: wait {wait:.3f} h exceeds {bound:.3f} h "
                    f"(horizon {horizon} h, headway {T:.3f} h); riders are "
                    f"waiting well past their own dispatch interval, so the "
                    f"queue is not clearing")
        # A service almost nobody rides is not a cheap service. VCC turns
        # rejected riders out to walk home, so a cell where the set-partitioning
        # seats nearly no one shows near-zero in-vehicle time against a large
        # walk -- and its provider cost FALLS, because the vehicles barely move.
        # Pittsburgh at Lambda=100 did exactly that: 0.1 min in-vehicle, 34.6 min
        # walk, provider cost dropping from 76 to 30 as demand doubled.
        if inveh is not None and walk is not None and walk > 0:
            if inveh < 0.02 * walk:
                problems.append(
                    f"{rel}: {name}: in-vehicle {inveh * 60:.1f} min against "
                    f"{walk * 60:.1f} min of walking -- almost no one is being "
                    f"carried, so this row prices a service that is not running")

        if row.get("design_failed"):
            problems.append(
                f"{rel}: {name}: no design was produced ({row['design_failed']}); "
                f"the row is a failed solve, not a service")
        elif raw_fleet is not None and raw_fleet < 1:
            # Zero vehicles and zero travel is what a failed solve looks like
            # from the outside, and scored on cost it beats every real design.
            problems.append(
                f"{rel}: {name}: raw fleet {raw_fleet} < 1"
                + (" with zero travel -- this is a failed design being scored "
                   "as a free service"
                   if abs(num("Total travel") or 0.0) < 1e-12 else ""))

        grid = row.get("selection_candidates")
        grids_by_service.setdefault(name, []).append((rel, grid))
        if grid and name not in CORNER and len(grid) < THIN_GRID:
            notes.append(
                f"{rel}: {name}: searched {len(grid)} design(s) -- thin next to "
                f"a method sweeping a full T grid")

    # A grid missing everywhere and a grid missing sometimes mean different
    # things, and two_panel_report._load_city already distinguishes them.  A
    # service that never records one is simply absent from the per-rider panel;
    # a service that records one for some cells and not others took the capacity
    # fallback on the rest, and those rows are infeasible designs.
    for name, entries in sorted(grids_by_service.items()):
        missing = [rel for rel, g in entries if not g]
        if not missing:
            continue
        if len(missing) == len(entries):
            notes.append(
                f"{name}: no candidate grid on any of its {len(entries)} rows, so "
                f"it is absent from the PER-RIDER panel entirely (present in the "
                f"aggregate panel only)")
        else:
            for rel in missing:
                problems.append(
                    f"{rel}: {name}: no candidate grid in a service that records "
                    f"them -- this row came from the capacity fallback and is an "
                    f"INFEASIBLE design")

    if expect_services is not None and len(seen) != expect_services:
        problems.append(
            f"{len(seen)} services produced rows, expected {expect_services}: "
            f"got {sorted(seen)}")

    return n, seen, problems, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--expect-services", type=int, default=None,
                    help="fail if a different number of services produced rows")
    ap.add_argument("--max-wait-h", type=float, default=None,
                    help="override the horizon a wait is checked against")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        print(f"no such directory: {args.root}")
        return 1

    n, seen, problems, notes = check(args.root, args.expect_services,
                                     args.max_wait_h)
    print(f"{n} rows under {args.root}")
    for name in sorted(seen):
        print(f"  {name}: {seen[name]}")
    if notes:
        print("\nnotes (not failures):")
        for m in notes:
            print(f"  {m}")
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for m in problems:
            print(f"  {m}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
