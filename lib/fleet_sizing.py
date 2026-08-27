"""Fleet sizing under the chance constraints of Proposition `thm:fleet_lb`.

This implements the procedure described in the manuscript appendix
`appendix:evalPhi` ("Evaluating Phi(D, S, z)"), which was previously specified
in the paper but ABSENT from the code:

    1. C_i* = T_i/V_i from the first-order condition   [already in
       algorithm._CQCP_benders, U-shaped in sqrt(C_i)]
    2. clip C_i* by the capacity chance constraint
    3. binary-search the SMALLEST integer V_i satisfying the return-time
       chance constraint                                [THIS MODULE]
    4. T_i* = C_i* * V_i*

Definitions (manuscript Proposition `thm:fleet_lb`):

    lambda_bar(N, eps) := sup{ lambda >= 0 :
                               sum_{k=0}^{N} e^-lambda lambda^k / k!  >=  1 - eps }

        i.e. the largest Poisson mean whose CDF at N still clears 1 - eps.
        Since the Poisson CDF equals the regularised upper incomplete gamma,
        P(X <= N; lambda) = gammaincc(N+1, lambda), this inverts in closed
        form as  lambda_bar(N, eps) = gammainccinv(N+1, 1 - eps).

    Qbar_i = ((s*T_i - K_i) / (beta * integral_{P_i} sqrt(f)))^2

        the maximum number of demands servable within one dispatch interval
        without violating the return-time constraint.

    V_i >= Lambda * T_i / min{lambda_bar(Q, eps), lambda_bar(Qbar_i, eps)}
           * integral_{P_i} f

KNOWN DISCREPANCY IN THE SOURCE MATERIAL
----------------------------------------
Proposition `thm:fleet_lb` writes the district demand mass as
`integral_{P_i} f`, which discretises to `sum_j x_ji`.  The appendix
`appendix:evalPhi` instead writes `sum_j (x_ji)^2` in both
\\eqref{equ:PhiT/VUB} and \\eqref{equ:Phireturnchance}.  These are not the
same quantity.  We follow the APPENDIX, because that is the evaluation
procedure being specified, and expose the choice as `MASS_CONVENTION` so it
can be flipped once the authors resolve which is intended.

PARAMETERS NOT FIXED BY THE MANUSCRIPT
--------------------------------------
* `eps` (chance-constraint violation level) has NO numeric value anywhere in
  the manuscript.  It is NOT the Wasserstein radius, which the code also
  calls `epsilon`.  Callers must pass it explicitly.
* `Q` (vehicle capacity): sections/HCT_Case.tex states "ridership is limited
  enough that vehicle capacity is not binding" for the HCT case, so the
  `min{}` selects the return-time term there.  Kept as a parameter anyway.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
from scipy.special import gammainccinv

# "sum_x2" follows appendix:evalPhi; "sum_x" follows Proposition thm:fleet_lb.
MASS_CONVENTION = "sum_x2"

# No default is provided for the chance-constraint level on purpose: the
# manuscript never fixes one, and silently choosing a value would bury a
# modelling assumption inside a library.
_EPS_UNSET = object()


def lambda_bar(N: float, eps: float) -> float:
    """Largest Poisson mean lambda with P(X <= N) >= 1 - eps.

    Closed form via the regularised upper incomplete gamma:
        P(X <= N; lambda) = gammaincc(N+1, lambda)
    so lambda_bar = gammainccinv(N+1, 1-eps).

    Returns 0.0 for N < 0 (no non-negative mean can satisfy the constraint).
    """
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must lie in (0,1), got {eps}")
    if N < 0:
        return 0.0
    return float(gammainccinv(float(N) + 1.0, 1.0 - eps))


def _district_mass(x_star: Sequence[float]) -> float:
    """District demand mass under the configured convention."""
    arr = np.asarray(list(x_star), dtype=float)
    arr = arr[np.isfinite(arr)]
    if MASS_CONVENTION == "sum_x2":
        return float(np.sum(arr ** 2))
    if MASS_CONVENTION == "sum_x":
        return float(np.sum(arr))
    raise ValueError(f"unknown MASS_CONVENTION {MASS_CONVENTION!r}")


def q_bar(T_i: float, K_i: float, speed: float, beta: float,
          x_star: Sequence[float]) -> float:
    """Qbar_i: max demands servable within one dispatch interval.

    Discrete form of \\eqref{equ:Phiequivalentcapacity}:
        Qbar_i = ((s*T_i - K_i)^2 / beta^2) * sum(x^2) / (sum(x))^2

    Returns -1.0 when s*T_i <= K_i, i.e. the interval is too short to even
    cover the linehaul, so no demand can be served and no V satisfies the
    constraint at this T.
    """
    slack = speed * T_i - K_i
    if slack <= 0:
        return -1.0
    arr = np.asarray(list(x_star), dtype=float)
    arr = arr[np.isfinite(arr)]
    s1 = float(np.sum(arr))
    s2 = float(np.sum(arr ** 2))
    if s1 <= 0:
        return -1.0
    return (slack ** 2 / (beta ** 2)) * (s2 / (s1 ** 2))


def optimal_fleet(
    C_star: float,
    K_i: float,
    x_star: Sequence[float],
    Lambda: float,
    beta: float,
    speed: float,
    eps: float,
    Q: float = float("inf"),
    V_max: int = 1024,
) -> Tuple[int, float, dict]:
    """Smallest integer V_i satisfying the return-time chance constraint.

    Implements step 3 of appendix:evalPhi by binary search, exploiting that
    Qbar_i is strictly increasing in T_i = C_star * V and lambda_bar is
    strictly increasing in Qbar_i, so feasibility is monotone in V.

    Returns
    -------
    (V_i, T_i, diagnostics)
        V_i == 0 signals no feasible fleet at or below `V_max`.
    """
    if C_star <= 0:
        raise ValueError(f"C_star must be positive, got {C_star}")

    mass = _district_mass(x_star)
    denom = Lambda * mass

    # Step 2 (capacity): bounds C_i and is independent of V.
    cap_bound = lambda_bar(Q, eps) / denom if denom > 0 else float("inf")
    capacity_binding = C_star > cap_bound

    def feasible(V: int) -> bool:
        T = C_star * V
        Qb = q_bar(T, K_i, speed, beta, x_star)
        if Qb < 0:
            return False
        if denom <= 0:
            return True
        return C_star <= lambda_bar(Qb, eps) / denom

    if not feasible(V_max):
        return 0, 0.0, {
            "reason": f"infeasible at V_max={V_max}",
            "mass": mass, "cap_bound": cap_bound,
            "capacity_binding": capacity_binding,
        }

    lo, hi = 1, V_max
    if feasible(1):
        V = 1
    else:
        # invariant: feasible(hi) is True, feasible(lo) is False
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid
        V = hi

    T = C_star * V
    return V, T, {
        "mass": mass,
        "cap_bound": cap_bound,
        "capacity_binding": capacity_binding,
        "q_bar": q_bar(T, K_i, speed, beta, x_star),
        "mass_convention": MASS_CONVENTION,
    }


# ---------------------------------------------------------------------------
# Moments-based interface (preferred).
#
# lib/evaluate.py already carries the two quantities Proposition thm:fleet_lb
# is written in terms of:
#     district_prob       == integral_{P_i} f          (district demand mass)
#     district_prob_sqrt  == integral_{P_i} sqrt(f)    (the BHH term)
# Using them directly avoids the sum_x vs sum_x^2 ambiguity noted above: this
# path follows the PROPOSITION exactly, with no discretisation reinterpretation.
# ---------------------------------------------------------------------------


def q_bar_from_moments(T_i: float, K_i: float, speed: float, beta: float,
                       sqrt_integral: float) -> float:
    """Qbar_i = ((s*T_i - K_i) / (beta * integral sqrt(f)))^2.

    Returns -1.0 when the interval cannot even cover the linehaul.
    """
    slack = speed * T_i - K_i
    if slack <= 0 or sqrt_integral <= 0 or beta <= 0:
        return -1.0
    return (slack / (beta * sqrt_integral)) ** 2


def optimal_fleet_from_moments(
    C_star: float,
    K_i: float,
    mass: float,
    sqrt_integral: float,
    Lambda: float,
    beta: float,
    speed: float,
    eps: float,
    Q: float = float("inf"),
    V_max: int = 1024,
) -> Tuple[int, float, dict]:
    """Smallest integer V_i satisfying Proposition thm:fleet_lb.

    The proposition states
        V_i >= Lambda * T_i / min{lambda_bar(Q,eps), lambda_bar(Qbar_i,eps)} * mass
    with T_i = C_star * V_i.  Substituting cancels V_i on both sides for the
    capacity term, leaving a bound on C_star; the return-time term retains a
    V-dependence through Qbar_i(T_i), which is what the binary search resolves.
    """
    if C_star <= 0:
        raise ValueError(f"C_star must be positive, got {C_star}")
    if mass < 0:
        raise ValueError(f"mass must be non-negative, got {mass}")

    denom = Lambda * mass
    cap_bound = (lambda_bar(Q, eps) / denom) if denom > 0 else float("inf")
    capacity_binding = C_star > cap_bound

    # Proposition thm:fleet_lb defines Qbar with the CONDITIONAL density f^{P_i},
    # normalised to integrate to 1 over the district, while the demand term uses
    # the region-wide f integrated over P_i (= mass).  Callers supply the
    # region-wide integral, so convert: f^{P_i} = f / mass gives
    # int sqrt(f^{P_i}) = int sqrt(f) / sqrt(mass).
    #
    # Without this Qbar came out 1/mass too large -- 27.9 against a true district
    # capacity of 9.3 -- and lambda_bar(Qbar) then lost the min{} to the capacity
    # term, so the return-time constraint stopped binding at all and the binary
    # search returned V=1 everywhere.  Simulated, that gave a 19.0 min tour against
    # a 14.4 min headway: rho = 1.32, a queue growing 4.6 min per cycle.
    cond_sqrt_integral = (sqrt_integral / math.sqrt(mass)) if mass > 0 else sqrt_integral

    def feasible(V: int) -> bool:
        Qb = q_bar_from_moments(C_star * V, K_i, speed, beta, cond_sqrt_integral)
        if Qb < 0:
            return False
        if denom <= 0:
            return True
        return C_star <= lambda_bar(Qb, eps) / denom

    if not feasible(V_max):
        return 0, 0.0, {"reason": f"infeasible at V_max={V_max}",
                        "mass": mass, "cap_bound": cap_bound,
                        "capacity_binding": capacity_binding}

    if feasible(1):
        V = 1
    else:
        lo, hi = 1, V_max
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid
        V = hi

    T = C_star * V
    return V, T, {
        "mass": mass,
        "sqrt_integral": sqrt_integral,
        "cap_bound": cap_bound,
        "capacity_binding": capacity_binding,
        "q_bar": q_bar_from_moments(T, K_i, speed, beta, cond_sqrt_integral),
        "basis": "proposition thm:fleet_lb",
    }
