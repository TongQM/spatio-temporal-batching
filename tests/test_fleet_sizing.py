import math
#!/usr/bin/env python3
"""Tests for lib/fleet_sizing.py against the manuscript definitions.

Run:  python tests/test_fleet_sizing.py
"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from lib.fleet_sizing import (lambda_bar, q_bar, optimal_fleet, _district_mass,
                              q_bar_from_moments, optimal_fleet_from_moments)

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}"); _fail.append(name)


def poisson_cdf(N, lam):
    """Direct sum from the definition: sum_{k=0}^{N} e^-lam lam^k / k!."""
    return sum(math.exp(-lam) * lam**k / math.factorial(k) for k in range(int(N) + 1))


def test_lambda_bar_matches_definition():
    """lambda_bar(N,eps) must be the sup{lambda : CDF(N;lambda) >= 1-eps}."""
    for N in (0, 1, 3, 8, 20):
        for eps in (0.01, 0.05, 0.10, 0.25):
            lam = lambda_bar(N, eps)
            # at lambda_bar the constraint holds with equality (to tolerance)
            assert abs(poisson_cdf(N, lam) - (1 - eps)) < 1e-8, \
                f"N={N} eps={eps}: CDF={poisson_cdf(N,lam):.10f} vs {1-eps}"
            # just above it, the constraint must fail (it is a supremum)
            assert poisson_cdf(N, lam * 1.001) < 1 - eps, \
                f"N={N} eps={eps}: not a supremum"


def test_lambda_bar_monotonicity():
    """Increasing in N (bigger capacity allows bigger mean) and in eps."""
    for eps in (0.01, 0.05, 0.2):
        vals = [lambda_bar(N, eps) for N in range(0, 15)]
        assert all(b > a for a, b in zip(vals, vals[1:])), f"not increasing in N at eps={eps}"
    for N in (0, 5, 12):
        vals = [lambda_bar(N, e) for e in (0.01, 0.05, 0.1, 0.3)]
        assert all(b > a for a, b in zip(vals, vals[1:])), f"not increasing in eps at N={N}"


def test_q_bar_increasing_in_T():
    x = [0.2, 0.3, 0.5]
    prev = -np.inf
    for T in np.linspace(0.3, 3.0, 25):
        v = q_bar(T, K_i=2.0, speed=18.7, beta=0.7120, x_star=x)
        assert v > prev, f"q_bar not increasing at T={T}"
        prev = v


def test_q_bar_infeasible_when_interval_below_linehaul():
    """s*T <= K means the vehicle cannot even cover linehaul."""
    assert q_bar(T_i=0.05, K_i=10.0, speed=18.7, beta=0.7120, x_star=[1.0]) == -1.0


def test_binary_search_equals_linear_scan():
    """The binary search must return exactly the smallest feasible V."""
    rng = np.random.default_rng(0)
    tested = 0
    for _ in range(200):
        n = int(rng.integers(2, 8))
        x = rng.random(n); x = x / x.sum()
        C = float(rng.uniform(0.05, 1.2))
        K = float(rng.uniform(0.0, 8.0))
        Lam = float(rng.uniform(10.0, 400.0))
        eps = float(rng.choice([0.01, 0.05, 0.1]))
        V, T, info = optimal_fleet(C, K, x, Lam, beta=0.7120,
                                   speed=18.710765208297367, eps=eps, V_max=512)

        mass = _district_mass(x)
        denom = Lam * mass

        def feas(v):
            Qb = q_bar(C * v, K, 18.710765208297367, 0.7120, x)
            if Qb < 0:
                return False
            return C <= lambda_bar(Qb, eps) / denom if denom > 0 else True

        scan = next((v for v in range(1, 513) if feas(v)), 0)
        assert V == scan, f"binary={V} scan={scan} (C={C:.3f} K={K:.2f} Lam={Lam:.1f} eps={eps})"
        if V > 0:
            assert abs(T - C * V) < 1e-12, "T != C*V"
            tested += 1
    assert tested > 20, f"too few feasible cases exercised ({tested})"


def test_feasibility_is_monotone_in_V():
    """Monotonicity is what makes binary search valid; verify it holds."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(2, 6))
        x = rng.random(n); x = x / x.sum()
        C = float(rng.uniform(0.05, 1.0)); K = float(rng.uniform(0.0, 6.0))
        Lam = float(rng.uniform(10.0, 300.0)); eps = 0.05
        denom = Lam * _district_mass(x)

        def feas(v):
            Qb = q_bar(C * v, K, 18.710765208297367, 0.7120, x)
            return False if Qb < 0 else (C <= lambda_bar(Qb, eps) / denom)

        seq = [feas(v) for v in range(1, 60)]
        first = next((i for i, b in enumerate(seq) if b), None)
        if first is not None:
            assert all(seq[first:]), "feasibility not monotone in V"


def test_eps_must_be_valid():
    for bad in (0.0, 1.0, -0.1, 1.5):
        try:
            lambda_bar(5, bad)
        except ValueError:
            continue
        raise AssertionError(f"eps={bad} should raise")


def test_moments_binary_search_equals_scan():
    """Moments-based search must also return the smallest feasible V."""
    rng = np.random.default_rng(3)
    tested = 0
    for _ in range(200):
        C = float(rng.uniform(0.05, 1.2)); K = float(rng.uniform(0.0, 8.0))
        mass = float(rng.uniform(0.05, 1.0)); sq = float(rng.uniform(0.1, 2.0))
        Lam = float(rng.uniform(10.0, 400.0)); eps = float(rng.choice([0.01, 0.05, 0.1]))
        V, T, info = optimal_fleet_from_moments(C, K, mass, sq, Lam, beta=0.7120,
                                                speed=18.710765208297367, eps=eps, V_max=512)
        denom = Lam * mass

        def feas(v):
            # Proposition thm:fleet_lb builds Qbar from the CONDITIONAL density
            # f^{P_i} = f / mass, so the region-wide sqrt-integral the caller
            # supplies must be divided by sqrt(mass). The scan mirrors the
            # implementation here on purpose; the invariant under test is that
            # the binary search returns the SMALLEST feasible V, not what the
            # feasibility formula is. test_two_q_bar_paths_agree pins the formula.
            Qb = q_bar_from_moments(C * v, K, 18.710765208297367, 0.7120,
                                    sq / math.sqrt(mass))
            return False if Qb < 0 else (C <= lambda_bar(Qb, eps) / denom)

        scan = next((v for v in range(1, 513) if feas(v)), 0)
        assert V == scan, f"binary={V} scan={scan}"
        if V > 0:
            tested += 1
    assert tested > 20, f"too few feasible cases ({tested})"


def test_two_q_bar_paths_agree():
    """q_bar (from x*) and q_bar_from_moments must give the same Qbar.

    They are two spellings of the same quantity and had drifted apart: q_bar
    carries sum(x^2)/(sum(x))^2, which IS the conditional-density normalisation
    of Proposition thm:fleet_lb, while q_bar_from_moments took a region-wide
    sqrt-integral and never divided by sqrt(mass). That made the moments path
    1/mass too generous -- 27.9 against a true district capacity of 9.3 on the
    toy grid -- so lambda_bar(Qbar) lost the min{} to the capacity term, the
    return-time constraint stopped binding, and the fleet search returned V=1
    everywhere it should have returned more.
    """
    rng = np.random.default_rng(11)
    for _ in range(60):
        n = int(rng.integers(2, 9))
        m = rng.random(n); m = m / m.sum() * float(rng.uniform(0.1, 1.0))
        x = np.sqrt(m)                       # x_j = sqrt(mass_j)
        area = 1.0                           # q_bar carries no area term
        T = float(rng.uniform(0.2, 2.0)); K = float(rng.uniform(0.0, 3.0))
        speed, beta = 18.710765208297367, 0.7120
        if speed * T - K <= 0:
            continue
        mass = float(np.sum(x ** 2))
        region_sqrt_integral = float(np.sum(x)) * math.sqrt(area)
        a = q_bar(T, K, speed, beta, x)
        b = q_bar_from_moments(T, K, speed, beta,
                               region_sqrt_integral / math.sqrt(mass))
        assert abs(a - b) / max(abs(a), 1e-12) < 1e-9, (
            f"q_bar paths disagree: {a:.6f} vs {b:.6f}")


def test_capacity_binding_flag():
    """A tiny capacity must mark the capacity constraint as binding."""
    _, _, info = optimal_fleet_from_moments(
        C_star=0.5, K_i=1.0, mass=0.5, sqrt_integral=1.0, Lambda=500.0,
        beta=0.7120, speed=18.7, eps=0.05, Q=1)
    assert info["capacity_binding"] is True, "Q=1 at Lambda=500 should bind"
    _, _, info2 = optimal_fleet_from_moments(
        C_star=0.5, K_i=1.0, mass=0.5, sqrt_integral=1.0, Lambda=500.0,
        beta=0.7120, speed=18.7, eps=0.05, Q=float("inf"))
    assert info2["capacity_binding"] is False, "infinite Q must not bind"


if __name__ == "__main__":
    print("fleet sizing (appendix:evalPhi step 3)")
    check("lambda_bar matches the definition", test_lambda_bar_matches_definition)
    check("lambda_bar monotone in N and eps", test_lambda_bar_monotonicity)
    check("q_bar increasing in T", test_q_bar_increasing_in_T)
    check("q_bar infeasible below linehaul", test_q_bar_infeasible_when_interval_below_linehaul)
    check("feasibility monotone in V", test_feasibility_is_monotone_in_V)
    check("binary search == linear scan", test_binary_search_equals_linear_scan)
    check("eps validated", test_eps_must_be_valid)
    check("moments binary search == scan", test_moments_binary_search_equals_scan)
    check("two q_bar paths agree", test_two_q_bar_paths_agree)
    check("capacity binding flag", test_capacity_binding_flag)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
