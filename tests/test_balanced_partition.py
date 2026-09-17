#!/usr/bin/env python3
"""Classic districting: compact districts subject to balanced demand.

The spatial lever of the 2x2 needs a partition that is NOT chosen by our
objective, and the honest choice is the one the districting literature already
uses.  Hess et al. (1965) minimise compactness SUBJECT TO balanced population;
our LBBD master at lib/algorithm.py is that same assignment model with the
balance constraint dropped and distance replaced by the spatio-temporal cost.

So the baseline is not a strawman built to lose -- it is the textbook model with
the constraint our formulation omits put back.  If the joint partition is worth
anything, it is worth something against THIS.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _toy(n_side=4):
    """A grid whose demand is deliberately lopsided.

    Balance and compactness disagree here: the dense corner has to be split
    across districts to balance mass, which a compactness-only rule would never
    do.  A test on uniform demand could not tell the two rules apart.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "scripts", "experiments"))
    from baseline_comparison import make_toy_geodata
    g = make_toy_geodata(n_side)
    ids = g.short_geoid_list
    w = {}
    for b in ids:
        i = ids.index(b)
        r, c = g.block_to_coord[i]
        w[b] = 10.0 if (r < n_side // 2 and c < n_side // 2) else 1.0
    tot = sum(w.values())
    return g, {b: v / tot for b, v in w.items()}


class BalancedHessTests(unittest.TestCase):
    def setUp(self):
        from lib.algorithm import Partition
        self.geodata, self.prob = _toy(4)
        self.K = 2
        self.part = Partition(self.geodata, self.K, self.prob, epsilon=0.0)
        self.centers = [self.geodata.short_geoid_list[0],
                        self.geodata.short_geoid_list[-1]]

    def _masses(self, a, centers):
        ids = self.geodata.short_geoid_list
        out = []
        for ci, c in enumerate(centers):
            out.append(sum(self.prob[ids[j]] for j in range(len(ids)) if a[j, ci] > 0.5))
        return out

    def test_every_block_is_assigned_exactly_once(self):
        a = self.part.hess_balanced(self.centers, self.prob, tol=0.2)
        np.testing.assert_allclose(a.sum(axis=1), 1.0, atol=1e-6)

    def test_each_center_is_in_its_own_district(self):
        a = self.part.hess_balanced(self.centers, self.prob, tol=0.2)
        ids = self.geodata.short_geoid_list
        for ci, c in enumerate(self.centers):
            self.assertGreater(a[ids.index(c), ci], 0.5)

    def test_demand_mass_lands_inside_the_tolerance(self):
        tol = 0.15
        a = self.part.hess_balanced(self.centers, self.prob, tol=tol)
        target = 1.0 / self.K
        for m in self._masses(a, self.centers):
            self.assertGreaterEqual(m, (1 - tol) * target - 1e-6)
            self.assertLessEqual(m, (1 + tol) * target + 1e-6)

    def test_the_balance_constraint_actually_binds(self):
        """Without it, compactness alone leaves the mass lopsided.

        If the unconstrained model already balanced demand, the lever would be
        measuring nothing.
        """
        plain = self.part._Hess_model(self.centers)
        spread_plain = max(self._masses(plain, self.centers)) - \
            min(self._masses(plain, self.centers))
        bal = self.part.hess_balanced(self.centers, self.prob, tol=0.15)
        spread_bal = max(self._masses(bal, self.centers)) - \
            min(self._masses(bal, self.centers))
        self.assertGreater(spread_plain, spread_bal,
                           "the balance constraint changed nothing -- this "
                           "instance cannot distinguish the two rules")

    def test_an_infeasible_tolerance_is_reported_not_silently_relaxed(self):
        """A tolerance no partition can meet must raise, never return a
        compactness-only answer wearing a balanced label.

        The real failure mode is a dominant block: one block holding more than
        an equal share plus the tolerance cannot be balanced by ANY assignment,
        because it has to go somewhere. That is not hypothetical -- a
        population-weighted city footprint can easily contain one.
        """
        from lib.algorithm import Partition
        ids = self.geodata.short_geoid_list
        heavy = {b: (0.9 if b == ids[0] else 0.1 / (len(ids) - 1)) for b in ids}
        part = Partition(self.geodata, 2, heavy, epsilon=0.0)
        with self.assertRaises(ValueError) as ctx:
            part.hess_balanced(self.centers, heavy, tol=0.1)
        self.assertIn("loosen the tolerance", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
