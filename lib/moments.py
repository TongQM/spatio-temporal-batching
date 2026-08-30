"""Per-district demand moments, computed once for every evaluator.

WHY THIS MODULE EXISTS
----------------------
Three quantities describe a district for costing purposes, and each was being
recomputed wherever it was needed:

  mass_i  = sum of demand probability over the district's blocks
  K_i     = ROUND-TRIP depot-to-district distance, 2 * min over the district
  alpha_i = BHH spatial term, sum_j sqrt(p_j * A_j) = integral_{P_i} sqrt(f)

They are not interchangeable spellings.  K_i is round-trip by the model's
definition, and using the one-way distance both halves the linehaul term and
corrupts the dispatch interval it is chosen against.  alpha_i here is the
REGION-WIDE sqrt-integral; the return-time constraint needs the conditional one,
integral sqrt(f^{P_i}) = alpha_i / sqrt(mass_i), and confusing the two made the
per-vehicle capacity 1/mass_i too large.  Keeping the definitions in one place is
what stops those distinctions from being re-decided per call site.

WHAT THIS MODULE DOES NOT DO
----------------------------
It reports the moments; it does not choose a fleet, clip an interval, or price
anything.  lib/fleet_sizing.py turns these into V_i, lib/capacity.py screens an
interval against them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class DistrictMoments:
    """Everything the cost model needs to know about one district."""
    root: str
    blocks: List[str]
    mass: float                 # demand probability carried by the district
    K_i: float                  # round-trip depot-to-district distance, km
    alpha: float                # integral_{P_i} sqrt(f), region-wide density

    @property
    def conditional_alpha(self) -> float:
        """integral sqrt(f^{P_i}) with f^{P_i} = f / mass_i.

        This is what Proposition thm:fleet_lb's Qbar is built from.  Using the
        region-wide alpha there makes Qbar 1/mass_i too large.
        """
        return self.alpha / math.sqrt(self.mass) if self.mass > 0 else self.alpha


def bhh_alpha(geodata, block_ids: List[str], prob_dict: Dict[str, float]) -> float:
    """BHH spatial term for a set of blocks: sum_j sqrt(p_j * A_j)."""
    return float(sum(
        math.sqrt(max(prob_dict.get(b, 0.0), 0.0)) * math.sqrt(float(geodata.get_area(b)))
        for b in block_ids
    ))


def round_trip_linehaul(geodata, depot_id: str, block_ids: List[str]) -> float:
    """K_i: twice the distance from the depot to the nearest block in the district.

    Round-trip per the model's definition of K_i.  Zero when the depot sits
    inside the district, which is legitimate and not an error.
    """
    if not block_ids:
        return 0.0
    return 2.0 * float(min(geodata.get_dist(depot_id, b) for b in block_ids))


def district_moments(design, geodata, prob_dict: Dict[str, float],
                     depot_id: Optional[str] = None) -> List[DistrictMoments]:
    """Moments for every district of a partition-based design, in root order."""
    assignment = getattr(design, "assignment", None)
    if assignment is None:
        raise ValueError("district_moments needs a partition-based design "
                         "with an assignment matrix")
    depot = depot_id or design.depot_id
    if not depot:
        raise ValueError("district_moments needs a depot; none was given and "
                         "the design does not carry one")

    block_ids = geodata.short_geoid_list
    N = len(block_ids)
    out: List[DistrictMoments] = []
    for i, root in enumerate(block_ids):
        if round(assignment[i, i]) != 1:
            continue
        blocks = [block_ids[j] for j in range(N) if round(assignment[j, i]) == 1]
        if not blocks:
            continue
        out.append(DistrictMoments(
            root=root,
            blocks=blocks,
            mass=float(sum(prob_dict.get(b, 0.0) for b in blocks)),
            K_i=round_trip_linehaul(geodata, depot, blocks),
            alpha=bhh_alpha(geodata, blocks, prob_dict),
        ))
    return out
