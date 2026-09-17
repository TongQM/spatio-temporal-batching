"""One capacity rule, applied to every service that batches.

WHY
---
Vehicle capacity was set independently by each baseline, and the values had
drifted apart: Temporal-only used 20, FR-Detour 15, the joint methods 12, VCC 3, while
Spatial-only, spatial-only and fixed-route had no capacity concept at all.  A service
comparison run that way is not a comparison of service designs, it is partly a
comparison of how big each author's vehicle was.

The gap is not cosmetic.  On the 5x5 grid at Lambda=300 with three districts,
Spatial-only's fixed T=0.5 h implies 50 users in one dispatch and Temporal-only's T=0.25 h
implies 25, against a 12-seat vehicle.  Both scored well below the joint design,
which respected the constraint and paid for it.  Screening the two literature
methods at the same capacity is what makes that comparison honest.

THE RULE
--------
For a batched service, one dispatch collects one headway of arrivals, so the
district's load per dispatch is Poisson with mean

    lambda_i = Lambda * mass_i * C_i

and the design is feasible when P(N_i <= Q) >= 1 - eps for every district, i.e.
when lambda_i <= lambda_bar(Q, eps).  This is the same constraint the joint
model applies internally (appendix:evalPhi step 2); the point of putting it here
is that it can also be applied from outside, to a service that never considered
it, without reaching into that service's solver.

NOT APPLICABLE
--------------
Fixed-route services board en route, so the binding quantity is peak on-board
occupancy over the circuit, not the size of one batch.  ``feasibility`` returns
``applicable=False`` for designs with no dispatch interval rather than guessing,
because silently calling them feasible would reintroduce the same unfairness in
the other direction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from lib.fleet_sizing import lambda_bar


@dataclass
class CapacityCheck:
    applicable: bool
    feasible: bool
    max_load: float                      # largest lambda_i across districts
    limit: float                         # lambda_bar(Q, eps)
    loads: Dict[str, float]              # root -> lambda_i
    reason: str = ""


def district_loads(design, geodata, prob_dict: Dict[str, float],
                   Lambda: float) -> Optional[Dict[str, float]]:
    """lambda_i = Lambda * mass_i * C_i per district, or None if not batched."""
    assignment = getattr(design, "assignment", None)
    intervals = getattr(design, "dispatch_intervals", None) or {}
    if assignment is None or not intervals:
        return None

    block_ids = geodata.short_geoid_list
    N = len(block_ids)

    # The design and the geodata must describe the same blocks.  The joint
    # baselines refine a synthetic grid before solving (synthetic_refine_factor),
    # so their assignment is in the REFINED index space while the caller usually
    # still holds the original geodata.  Indexing a 100x100 assignment with the
    # original 25 block ids succeeds -- the indices are in range -- and returns
    # loads for entirely different districts.  A silent wrong answer here reads
    # as "capacity fine" or "capacity violated" with equal confidence, so refuse
    # instead: the caller must pass the geodata the design was built on
    # (design.service_metadata["refined_geodata"] when present).
    shape = np.shape(assignment)
    if len(shape) != 2 or shape[0] != N:
        raise ValueError(
            f"assignment is {shape} but geodata has {N} blocks; the design and "
            f"the geodata describe different block sets. Pass the geodata the "
            f"design was solved on -- for a refined synthetic design that is "
            f"design.service_metadata['refined_geodata'].")

    loads: Dict[str, float] = {}
    for i, root in enumerate(block_ids):
        if round(assignment[i, i]) != 1:
            continue
        assigned = [j for j in range(N) if round(assignment[j, i]) == 1]
        if not assigned:
            continue
        mass = sum(prob_dict.get(block_ids[j], 0.0) for j in assigned)
        C_i = float(intervals.get(root, 0.0))
        if C_i <= 0:
            continue
        loads[root] = float(Lambda) * mass * C_i
    return loads or None


def feasibility(design, geodata, prob_dict: Dict[str, float], Lambda: float,
                capacity: float, eps: float = 0.05) -> CapacityCheck:
    """Does every district's dispatch fit in a Q-seat vehicle w.p. 1 - eps?"""
    loads = district_loads(design, geodata, prob_dict, Lambda)
    limit = float(lambda_bar(float(capacity), float(eps)))
    if loads is None:
        return CapacityCheck(
            applicable=False, feasible=True, max_load=float("nan"),
            limit=limit, loads={},
            reason="no dispatch interval; capacity is peak occupancy, not batch size",
        )
    worst = max(loads.values())
    # A design that BINDS this constraint must pass it.  The joint model clips
    # each district's headway to its own capacity bound, so an optimal design at
    # a binding regime lands exactly on lambda_bar -- and the two sides then
    # compute the load slightly differently: the model uses the CQCP's
    # worst-case mass (x_star^2, good to solver tolerance), this screen
    # recomputes it from the exact nominal prob_dict.  They agree to about 1e-8
    # relative, which an absolute 1e-9 tolerance is too tight to accept.
    #
    # Measured on Pittsburgh: load 7.689578588972562 against limit
    # 7.689578291630865, over by 3e-7 -- inside the optimiser's own precision,
    # yet rejected.  That discarded five of nine cells of the policy ablation,
    # every one at wr=1 where capacity binds and the clip fires, and reported
    # them as "no capacity-feasible design" rather than as a tolerance artifact.
    #
    # Relative, because the discrepancy is a relative solver accuracy: an
    # absolute slack is too tight for a large lambda_bar and too loose for a
    # small one.  1e-6 is far below any violation that means anything -- one
    # extra rider on a 12-seat vehicle is a 13% overload, not a 0.0001% one.
    tol = max(1e-9, 1e-6 * limit)
    ok = bool(worst <= limit + tol)
    return CapacityCheck(
        applicable=True, feasible=ok,
        max_load=float(worst), limit=limit, loads=loads,
        reason="" if ok
        else f"district load {worst:.2f} exceeds lambda_bar({capacity:g},{eps:g})={limit:.2f}",
    )


def max_interval_for_capacity(Lambda: float, mass: float, capacity: float,
                              eps: float = 0.05) -> float:
    """Largest headway a Q-seat vehicle can serve: lambda_bar(Q,eps)/(Lambda*mass)."""
    denom = float(Lambda) * float(mass)
    if denom <= 0:
        return float("inf")
    return float(lambda_bar(float(capacity), float(eps))) / denom
