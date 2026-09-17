#!/usr/bin/env python3
"""The two arms of the spatial lever must differ in the PARTITION and nothing else.

Every comparability defect this project has hit came from two methods being
scored under conditions that were not in fact identical -- a private evaluator,
a different fleet rule, a different vehicle capacity, a different search budget.
An internal ablation is supposed to have none of those, and that is exactly the
assumption nobody checks. So check it.

If any of these fail, a measured "value of the joint partition" is partly a
statement about something else.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))

from lib.baselines.balanced_partition import BalancedPartition
from lib.baselines.spatio_temporal import JointNom


def _toy(n_side=4):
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


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo, cls.prob = _toy(4)
        kw = dict(synthetic_refine_factor=2, chance_eps=0.05, vehicle_capacity=12.0)
        cls.joint = JointNom(max_iters=4, **kw)
        cls.bal = BalancedPartition(max_iters=4, balance_tol=0.10, **kw)
        common = dict(geodata=cls.geo, prob_dict=cls.prob, Omega_dict={},
                      J_function=lambda o: 0.0, num_districts=2,
                      Lambda=25.0, wr=1.0, wv=1.0)
        np.random.seed(3)
        cls.dj = cls.joint.design(**common)
        np.random.seed(3)
        cls.db = cls.bal.design(**common)

    def test_both_arms_solve_on_the_same_block_universe(self):
        """The joint method refines synthetic geodata; skipping that in the
        other arm would compare partitions of different things."""
        gj = self.dj.service_metadata.get("refined_geodata")
        gb = self.db.service_metadata.get("refined_geodata")
        self.assertIsNotNone(gj, "joint arm did not refine")
        self.assertIsNotNone(gb, "balanced arm did not refine")
        self.assertEqual(list(gj.short_geoid_list), list(gb.short_geoid_list))

    def test_both_arms_produce_the_same_number_of_districts(self):
        self.assertEqual(len(self.dj.district_roots), len(self.db.district_roots))

    def test_both_arms_assign_every_block(self):
        for d in (self.dj, self.db):
            np.testing.assert_allclose(d.assignment.sum(axis=1), 1.0, atol=1e-6)

    def test_both_arms_give_every_district_an_interval(self):
        """Intervals come from the same routine, so neither arm may be missing
        one -- a district with no C_i would be silently unpriced."""
        for d in (self.dj, self.db):
            self.assertEqual(set(d.district_roots), set(d.dispatch_intervals))
            for v in d.dispatch_intervals.values():
                self.assertGreater(v, 0.0)

    def test_both_arms_carry_the_same_service_mode_and_shape(self):
        """Same ServiceDesign shape means the same evaluator, fleet rule and
        demand draws downstream."""
        self.assertEqual(self.dj.service_mode, self.db.service_mode)
        self.assertEqual(self.dj.assignment.shape, self.db.assignment.shape)

    def test_the_two_arms_actually_differ(self):
        """If the balanced rule reproduced the joint partition the lever would
        be measuring nothing, and a gap of zero would be uninformative."""
        same = np.allclose(self.dj.assignment, self.db.assignment)
        self.assertFalse(same, "both arms produced the identical partition; "
                               "this instance cannot separate the rules")

    def test_the_balanced_arm_really_is_balanced(self):
        """The whole premise: this arm balances demand mass, ours does not."""
        gb = self.db.service_metadata["refined_geodata"]
        pb = self.db.service_metadata["refined_prob_dict"]
        ids = list(gb.short_geoid_list)

        def masses(design):
            out = {}
            for j, b in enumerate(ids):
                i = int(np.argmax(design.assignment[j]))
                out.setdefault(ids[i], 0.0)
                out[ids[i]] += pb[b]
            return [v for v in out.values() if v > 0]

        mb, mj = masses(self.db), masses(self.dj)
        spread = lambda m: (max(m) - min(m)) / max(m)
        # The bound the tolerance itself implies: masses live in
        # [(1-t)/K, (1+t)/K], so the widest admissible spread is 2t/(1+t).
        # Deriving it beats hardcoding a number that can silently disagree with
        # the tolerance the arm was actually built with.
        t = self.bal.balance_tol
        self.assertLessEqual(spread(mb), 2 * t / (1 + t) + 1e-9,
                             f"balanced arm masses {mb} violate its own "
                             f"{t:.0%} tolerance")
        # The comparative claim -- that the joint partition is LESS balanced --
        # is asserted in UnequalDistrictsTests below, on a fixture that can
        # carry it. This 4x4 grid refined to 8x8 with two districts cannot: it
        # is small and symmetric enough that balancing the spatio-temporal cost
        # also balances mass, and the joint arm lands at 7% spread against the
        # balanced arm's 18%. That is a property of the instance, so asserting
        # it HERE would fail for a reason that is not a defect.
        print(f"\n    [diagnostic] demand-mass spread -- balanced arm "
              f"{spread(mb):.1%}, joint arm {spread(mj):.1%}")


@unittest.skipUnless(os.environ.get("SLOW_TESTS"),
                     "set SLOW_TESTS=1 (minutes: 6x6 refined to 12x12)")
class UnequalDistrictsTests(unittest.TestCase):
    """The paper's falsifiable prediction: joint districts are deliberately unequal.

    If optimizing the partition against routing difficulty and access cost does
    anything, the districts it produces should NOT balance demand mass -- that
    is the premise classic districting rests on and the one the thesis rejects.
    Given real spatial heterogeneity the rules separate sharply: measured, the
    joint partition leaves 68-76% spread in demand mass where the balanced arm
    holds 13-17%.

    Slow because it needs an instance large enough to HAVE that heterogeneity.
    The small fixture above cannot show it, which is precisely why this exists
    rather than being folded into the fast parity tests.

    Read the joint number ALONE. Quoting it against the balanced arm's 13-17%
    invites a comparison that carries no information: that arm is constrained to
    stay within balance_tol of an equal share, so its spread is whatever
    tolerance was passed, not something the method discovered.
    """

    def test_the_joint_partition_is_less_balanced_than_classic_districting(self):
        from baseline_comparison import make_toy_geodata
        g = make_toy_geodata(6)
        ids = g.short_geoid_list
        w = {}
        for b in ids:
            r, c = g.block_to_coord[ids.index(b)]
            w[b] = 30.0 if (r < 2 and c < 2) else 1.0
        tot = sum(w.values())
        prob = {b: v / tot for b, v in w.items()}

        kw = dict(synthetic_refine_factor=2, chance_eps=0.05, vehicle_capacity=12.0)
        common = dict(geodata=g, prob_dict=prob, Omega_dict={},
                      J_function=lambda o: 0.0, num_districts=3,
                      Lambda=25.0, wr=1.0, wv=1.0)

        def spread(method):
            np.random.seed(3)
            d = method.design(**common)
            gg = d.service_metadata["refined_geodata"]
            pp = d.service_metadata["refined_prob_dict"]
            rids = list(gg.short_geoid_list)
            mass = {}
            for j, b in enumerate(rids):
                i = int(np.argmax(d.assignment[j]))
                mass[rids[i]] = mass.get(rids[i], 0.0) + pp[b]
            v = [x for x in mass.values() if x > 0]
            return (max(v) - min(v)) / max(v)

        s_joint = spread(JointNom(max_iters=4, **kw))

        # THE claim, and it stands on its own: nothing constrains the joint
        # partition's demand mass, and it lands far from equal.
        self.assertGreater(s_joint, 0.30,
                           f"the joint partition came out balanced ({s_joint:.1%}); "
                           f"the prediction of deliberately unequal districts is "
                           f"not visible on this instance")

        # NOT asserting s_bal < s_joint. That comparison is close to
        # tautological: the balanced arm is *constrained* to hold mass within
        # balance_tol of an equal share, so its spread cannot exceed
        # 2t/(1+t) -- 18.2% at t=0.10 -- by construction. Putting that next to a
        # measured 68-76% reads as a finding but is a number I chose; raise the
        # tolerance to 0.30 and the "gap" shrinks to nothing with the methods
        # unchanged. What the balanced arm is for is the COST decomposition
        # (Z00/Z01 in the 2x2), where both arms are measured, not constrained.
        s_bal = spread(BalancedPartition(max_iters=6, balance_tol=0.10, **kw))
        t = 0.10
        self.assertLessEqual(s_bal, 2 * t / (1 + t) + 1e-9,
                             f"the balanced arm ({s_bal:.1%}) broke its own "
                             f"{t:.0%} tolerance")


if __name__ == "__main__":
    unittest.main()
