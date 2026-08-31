#!/usr/bin/env python3
"""Provider cost must be a TOTAL across the region in every evaluator.

Cross-mode comparison is part of this paper's contribution, so every service
mode has to report provider travel in the same units.  base.py previously
weighted its provider terms by district demand mass while fully_od, vcc,
carlsson and fr_detour all reported totals, which understated the joint
methods' provider cost by roughly the district count and reversed at least one
published comparison (Joint vs Spatial-only).

Run:  python tests/test_convention.py
"""
import os, re, sys, pathlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def _statement(src, name, sep="="):
    """Return a whole assignment/accumulation statement, continuation lines included.

    Single-line regexes miss multi-line statements, which produced a false
    failure when acc_invehicle was wrapped across two lines.
    """
    pat = re.compile(rf"^\s*{name}\s*\{sep}=?\s*", re.M) if sep == "+" else \
          re.compile(rf"^\s*{name}\s*=\s*", re.M)
    m = pat.search(src)
    if not m:
        return None
    i = m.end()
    depth, out = 0, []
    for ch in src[i:]:
        out.append(ch)
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "\n" and depth <= 0:
            break
    return "".join(out)

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)


def test_base_provider_terms_are_not_demand_weighted():
    src = pathlib.Path("lib/baselines/base.py").read_text()
    for term in ("acc_linehaul", "acc_in_district", "acc_odd", "acc_fleet"):
        line = _statement(src, term)
        assert line is not None, f"{term} not found"
        assert "p_dist" not in line, (
            f"{term} is demand-weighted: {line.strip()}. Provider quantities are "
            f"totals across the region; other evaluators report totals.")


def test_evaluate_design_provider_terms_are_totals():
    """base.py has TWO aggregation blocks. simulate_design and evaluate_design.

    JointDRO/JointNom call evaluate_design, not simulate_design, so fixing only
    the first left the joint methods unchanged and the discrepancy invisible.
    """
    src = pathlib.Path("lib/baselines/base.py").read_text()
    body = src[src.index("def evaluate_design("):]
    for term in ("acc_linehaul", "acc_in_district", "acc_odd"):
        line = _statement(body, term, sep="+")
        assert line is not None, f"{term} accumulation not found in evaluate_design"
        assert "district_prob" not in line, (
            f"evaluate_design {term} is demand-weighted: {line.strip()}")


def test_evaluate_design_user_terms_stay_weighted():
    src = pathlib.Path("lib/baselines/base.py").read_text()
    body = src[src.index("def evaluate_design("):]
    for term in ("acc_wait", "acc_invehicle"):
        line = _statement(body, term, sep="+")
        assert line is not None and "district_prob" in line, f"{term} must stay weighted"


def test_base_user_terms_stay_demand_weighted():
    """User time is an average over users, so it MUST stay weighted."""
    src = pathlib.Path("lib/baselines/base.py").read_text()
    for term in ("acc_wait", "acc_invehicle"):
        line = _statement(src, term)
        assert line is not None and "p_dist" in line, f"{term} must stay demand-weighted"


def test_per_scenario_matches_reported_quantity():
    """SE replicates must be in the same units as the reported cost."""
    src = pathlib.Path("lib/baselines/base.py").read_text()
    m = re.search(r"_in_district_per_scen = \((.*?)\)\.sum\(axis=1\)", src, re.S)
    assert m, "_in_district_per_scen not found"
    assert "p_dist" not in m.group(1), (
        "per-scenario replicates are demand-weighted but the reported "
        "in_district_cost is a total; the standard error would not match.")


def test_tour_conventions_are_not_mixed():
    """A depot-inclusive tour must not also be charged a separate linehaul.

    simulate_design's tour is _nn_tsp_length (depot -> points -> depot), so the
    depot legs are already inside it and acc_linehaul must be zero.
    evaluate_design's tour is the BHH closed form, which excludes the depot, so
    it must charge K_i separately.  Mixing the two double-counts depot access.
    """
    src = pathlib.Path("lib/baselines/base.py").read_text()
    sim = src[src.index("def simulate_design("):src.index("def evaluate_design(")]
    ev = src[src.index("def evaluate_design("):]

    assert "_nn_tsp_length" in sim, "simulate_design no longer uses the NN tour; recheck convention"
    m = re.search(r"^\s*acc_linehaul\s*=\s*(.+)$", sim, re.M)
    assert m and m.group(1).strip().startswith("0"), (
        "simulate_design charges linehaul on top of a depot-inclusive NN tour, "
        "which double-counts depot access")

    assert "beta" in ev or "BETA" in ev, "evaluate_design no longer uses BHH; recheck convention"
    m2 = re.search(r"^\s*acc_linehaul\s*\+=\s*(.+)$", ev, re.M)
    assert m2 and "period_linehaul" in m2.group(1), (
        "evaluate_design must charge K_i separately, since its BHH tour excludes the depot")


def test_in_vehicle_is_measured_per_user_not_approximated():
    """simulate_design must read each user's ride off the realised tour.

    _nn_tsp_route returns `cumulative`, the distance from the depot to each
    visited point, which is exactly what that user rides. The old code called
    _nn_tsp_length, discarded it, and used half the tour for everyone. That made
    a batched user appear to ride LESS than a door-to-door user to the same
    destination, and made ride length independent of demand when a fuller tour
    means a longer ride for everyone on it.

    Every other evaluator here already measures per user.
    """
    src = pathlib.Path("lib/baselines/base.py").read_text()
    sim = src[src.index("def simulate_design("):src.index("def evaluate_design(")]
    assert "_nn_tsp_route" in sim, (
        "simulate_design must use _nn_tsp_route to get per-user cumulative "
        "distances, not _nn_tsp_length which returns only the tour total")
    assert "ride_km_all" in sim, "per-user ride distances are not collected"
    # The assignment may go through an intermediate, so check the guarded block
    # rather than the single statement.
    i = sim.index("acc_invehicle")
    block = sim[max(0, i - 400): i + 400]
    assert "ride_km_all" in block, (
        "in-vehicle time is still the half-tour approximation rather than the "
        "measured per-user rides")
    assert "avg_tour_km / (2.0 * speed_kmh)" in block, (
        "the half-tour fallback should remain for the case where no tour was "
        "simulated, but it must not be the primary path")


def test_other_evaluators_already_measure_per_user():
    """Guard the ones that were already correct, so a refactor cannot regress them."""
    import pathlib as _p
    expect = {
        # carlsson.py is absent on purpose: Spatial-only has no evaluator of its
        # own any more and is measured by simulate_design, guarded above.
        "lib/baselines/fully_od.py":      "one_way_km",
        "lib/baselines/vcc.py":           "departure_h",
        "lib/baselines/temporal_only.py": "_delivery_times_from_routes",
        "lib/baselines/fr_detour.py":     "arrival_h",
    }
    for f, marker in expect.items():
        src = _p.Path(f).read_text()
        assert marker in src, (
            f"{f} no longer references {marker}; it may have regressed from "
            f"per-user measurement to an aggregate approximation")


def test_rider_terms_in_the_design_objective_are_times_not_distances():
    """The design objective's rider terms must be divided by a SPEED.

    alpha_i * ci is the tour in kilometres. It used to be divided by wv, which
    .claude/rules/baseline_sweep.md defines as a provider cost weight
    [cost / vehicle-km] and explicitly says must not be read as a speed. With wv
    pinned to 1.0 in regime view, that term stayed in kilometres and was summed
    with a wait term in hours: rider travel measured 6.1x rider wait where the
    physical ratio is about 0.2x, so the first-order condition was set by tour
    length rather than by any trade-off against waiting.
    """
    for path, fn in (("lib/algorithm.py", "g_bar_objective"),
                     ("lib/baselines/base.py", "g_prime")):
        src = pathlib.Path(path).read_text()
        i = src.index(f"def {fn}(")
        block = src[i:i + 2200]
        assert "wr / wv" not in block and "(wr/wv)" not in block, (
            f"{path}:{fn} still divides a rider distance term by wv, a cost "
            f"weight, instead of by a speed")
        assert "speed_kmh" in block, (
            f"{path}:{fn} must divide its rider distance terms by speed_kmh")


def test_speed_is_one_constant_not_two():
    """A single physical speed, so fleet sizing and the objective agree.

    base.py used to define its own VEHICLE_SPEED_KMH = 30.0 while algorithm.py
    had no speed at all.
    """
    from lib.constants import VEHICLE_SPEED_KMH as c_speed
    from lib.baselines.base import VEHICLE_SPEED_KMH as b_speed
    assert c_speed == b_speed, "base must source the speed from lib.constants"
    src = pathlib.Path("lib/baselines/base.py").read_text()
    assert "VEHICLE_SPEED_KMH = 30.0" not in src, (
        "base.py redefines the speed instead of importing it")


if __name__ == "__main__":
    print("provider/user aggregation convention")
    check("base provider terms are totals", test_base_provider_terms_are_not_demand_weighted)
    check("base user terms stay weighted", test_base_user_terms_stay_demand_weighted)
    check("SE replicates match reported units", test_per_scenario_matches_reported_quantity)
    check("evaluate_design provider terms are totals", test_evaluate_design_provider_terms_are_totals)
    check("evaluate_design user terms stay weighted", test_evaluate_design_user_terms_stay_weighted)
    check("tour conventions are not mixed", test_tour_conventions_are_not_mixed)
    check("in-vehicle measured per user", test_in_vehicle_is_measured_per_user_not_approximated)
    check("other evaluators measure per user", test_other_evaluators_already_measure_per_user)
    check("rider terms are times not distances", test_rider_terms_in_the_design_objective_are_times_not_distances)
    check("one speed constant", test_speed_is_one_constant_not_two)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
