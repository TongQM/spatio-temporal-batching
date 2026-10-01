"""Workload reference partition P^W_k (plan section 3).

    W(P; c_ref) = max_i { (K_i + F_i)/c_ref + alpha_i(P)/sqrt(c_ref) }

the provider part of h_i at a fixed anchor headway.  User time and fleet are
deliberately excluded; every arm built on the reference is then scheduled and
scored under its own full objective.  The anchor is a construction convention,
not a dispatch interval imposed on any arm.
"""
from __future__ import annotations

import numpy as np

from lib.campaign.model import district_moments

ANCHOR_MIN = 60.0
SENSITIVITY_ANCHORS_MIN = (30.0, 120.0)


def workload(inst, members, Lambda: float, c_ref_h: float, beta: float) -> float:
    mom = district_moments(inst, members)
    alpha = beta * np.sqrt(Lambda) * mom.sqrt_int
    return (mom.K + mom.F) / c_ref_h + alpha / np.sqrt(c_ref_h)


class WorkloadObjective:
    def __init__(self, inst, Lambda: float, anchor_min: float = ANCHOR_MIN,
                 beta: float = 0.7120):
        self.inst = inst
        self.Lambda = float(Lambda)
        self.c = float(anchor_min) / 60.0
        self.beta = beta
        self._cache = {}

    def district(self, members) -> float:
        key = tuple(sorted(members))
        v = self._cache.get(key)
        if v is None:
            v = workload(self.inst, key, self.Lambda, self.c, self.beta)
            self._cache[key] = v
        return v

    def __call__(self, dists) -> float:
        return max(self.district(d) for d in dists)
