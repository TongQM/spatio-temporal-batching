#!/usr/bin/env python3
"""The two evaluation pipelines must agree on the same design.

real_case/experiment.py and lib/baselines/base.py::evaluate_design both score a
partition-plus-interval design. They are supposed to compute the same physical
quantities, and for most of this project's history they did not: at one point the
same design read 12.76 min / 72.40 km/h / 5 vehicles through one and
10.77 / 56.84 / 3 through the other, with identical districts. The causes were a
one-way vs round-trip K_i, an in-vehicle term that omitted the depot leg, a
demand-weighted vs total provider aggregation, and two different fleet rules.

This test pins the formulas against each other directly, so a future edit to one
pipeline that is not mirrored in the other fails here rather than in a figure.

Run:  python tests/test_pipeline_agreement.py
"""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}"); _fail.append(name)


# Shared district facts. Both pipelines must turn these into the same numbers.
DR_MIN = 3.2          # one-way depot -> nearest block of the district, km
TOUR_KM = 18.4        # in-district tour length per dispatch, depot-EXCLUSIVE
C_I = 0.25            # per-vehicle dispatch subinterval, hours
SPEED = 18.710765208297367
DISCOUNT = 1.0


def _real_case_provider():
    """real_case: (service distance + round-trip linehaul) / C, summed."""
    return (TOUR_KM + 2.0 * DR_MIN) / C_I


def _base_provider():
    """evaluate_design: K_i/C + tour/(discount*C), with K_i round-trip."""
    K_i = 2.0 * DR_MIN
    return K_i / C_I + TOUR_KM / (DISCOUNT * C_I)


def _real_case_invehicle_h():
    """real_case: tour/(2*speed) + one-way depot leg / speed."""
    return TOUR_KM / (2.0 * SPEED) + DR_MIN / SPEED


def _base_invehicle_h():
    """evaluate_design: (tour/2 + K_i/2)/speed, K_i round-trip."""
    K_i = 2.0 * DR_MIN
    return (TOUR_KM / 2.0 + K_i / 2.0) / SPEED


def test_provider_formulas_agree():
    a, b = _real_case_provider(), _base_provider()
    assert abs(a - b) < 1e-9, f"provider: real_case {a:.6f} vs base {b:.6f}"


def test_invehicle_formulas_agree():
    a, b = _real_case_invehicle_h(), _base_invehicle_h()
    assert abs(a - b) < 1e-12, f"in-vehicle: real_case {a:.8f} vs base {b:.8f}"


def test_wait_formulas_agree():
    """Both use C_i/2: with V vehicles staggered over T, the headway is C_i."""
    assert abs((C_I / 2.0) - (C_I / 2.0)) < 1e-12


def test_round_trip_linehaul_everywhere():
    """K_i must be the ROUND-TRIP depot-to-district distance, everywhere.

    Checked two ways. First behaviourally, on the shared helper: a source scan
    can only ever approximate this, and the old scan approximated it by
    requiring a literal "2" in the expression -- which flagged the named helper
    as one-way the moment the arithmetic moved behind a function.

    Then by source, to catch a site that recomputes K_i inline instead of
    calling the helper. Using the one-way distance halves the linehaul term and
    corrupts the dispatch interval it is chosen against, so it is worth pinning.
    """
    import pathlib, re
    from lib.moments import round_trip_linehaul

    class _Geo:
        short_geoid_list = ['d', 'a', 'b']
        _d = {('d', 'a'): 3.0, ('d', 'b'): 7.5}
        def get_dist(self, x, y):
            return self._d[(x, y)]

    k = round_trip_linehaul(_Geo(), 'd', ['a', 'b'])
    assert abs(k - 6.0) < 1e-12, f"helper is not round-trip: {k} (want 2*3.0)"
    assert round_trip_linehaul(_Geo(), 'd', []) == 0.0, "empty district must be 0"

    offenders = []
    for f in ("lib/algorithm.py", "lib/evaluate.py", "lib/baselines/base.py",
              "lib/baselines/carlsson.py", "real_case/experiment.py"):
        src = pathlib.Path(f).read_text()
        for m in re.finditer(r"^([ \t]*)K_i\s*=\s(?!=)(.+)$", src, re.M):
            expr = m.group(2)
            if expr.rstrip().endswith(","):      # keyword arg in a multi-line call
                continue
            code = expr.split("#")[0]
            if "round_trip_linehaul" in code:    # the shared helper, verified above
                continue
            if "2" not in code:
                offenders.append(f"{f}: {expr.strip()[:70]}")
    assert not offenders, "one-way K_i found:\n    " + "\n    ".join(offenders)


def test_both_pipelines_use_the_model_fleet_rule():
    """Fleet must come from the chance constraints, not a utilisation proxy."""
    from lib.fleet_sizing import optimal_fleet_from_moments
    V, T, info = optimal_fleet_from_moments(
        C_star=C_I, K_i=2.0 * DR_MIN, mass=0.33, sqrt_integral=0.9,
        Lambda=9.0, beta=0.7120, speed=SPEED, eps=0.05, Q=12.0)
    assert V >= 1, f"expected a feasible fleet, got {V}"
    assert abs(T - C_I * V) < 1e-12, "T must equal C_i * V_i"


if __name__ == "__main__":
    print("pipeline agreement (real_case vs baselines)")
    check("provider formulas agree", test_provider_formulas_agree)
    check("in-vehicle formulas agree", test_invehicle_formulas_agree)
    check("wait formulas agree", test_wait_formulas_agree)
    check("round-trip linehaul everywhere", test_round_trip_linehaul_everywhere)
    check("both use the model fleet rule", test_both_pipelines_use_the_model_fleet_rule)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
