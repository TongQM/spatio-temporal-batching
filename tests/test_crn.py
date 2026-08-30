#!/usr/bin/env python3
"""Tests for lib/crn.py -- shared demand realisations, MC error, invariants.

Run:  python tests/test_crn.py
"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from lib.crn import (sample_demand_scenarios, summarize, Estimate, paired_difference,
                     check_horizon_covers_cycles, check_all_demand_served,
                     check_throughput, InvariantError)

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}"); _fail.append(name)


class _Geo:
    """Minimal geodata stub: 4 blocks on a unit square, 1 km^2 each."""
    short_geoid_list = ['a', 'b', 'c', 'd']
    _pos = {'a': (0, 0), 'b': (1000, 0), 'c': (0, 1000), 'd': (1000, 1000)}
    def get_position(self, b): return self._pos[b]
    def get_area(self, b): return 1.0


PROB = {'a': 0.4, 'b': 0.3, 'c': 0.2, 'd': 0.1}


def test_same_seed_identical_realisations():
    """CRN core property: same seed -> byte-identical demand."""
    a = sample_demand_scenarios(_Geo(), PROB, Lambda=9.0, n_scenarios=50, seed=7)
    b = sample_demand_scenarios(_Geo(), PROB, Lambda=9.0, n_scenarios=50, seed=7)
    assert len(a) == len(b) == 50
    for x, y in zip(a.scenarios, b.scenarios):
        assert x.shape == y.shape and np.allclose(x, y), "realisations differ"


def test_different_seed_differs():
    a = sample_demand_scenarios(_Geo(), PROB, Lambda=9.0, n_scenarios=50, seed=1)
    b = sample_demand_scenarios(_Geo(), PROB, Lambda=9.0, n_scenarios=50, seed=2)
    assert not np.array_equal(a.counts, b.counts), "different seeds gave identical counts"


def test_counts_match_poisson_mean():
    Lam, H, n = 9.0, 2.0, 4000
    s = sample_demand_scenarios(_Geo(), PROB, Lambda=Lam, horizon_h=H,
                                n_scenarios=n, seed=3)
    got, want = s.counts.mean(), Lam * H
    assert abs(got - want) < 4 * math.sqrt(want / n), f"mean count {got:.3f} vs {want}"
    # Poisson: variance == mean
    assert abs(s.counts.var() - want) < 0.15 * want, "variance far from Poisson"


def test_spatial_distribution_follows_prob():
    s = sample_demand_scenarios(_Geo(), PROB, Lambda=50.0, n_scenarios=800, seed=4)
    allb = np.concatenate([b for b in s.block_of if b.size])
    frac = np.array([(allb == i).mean() for i in range(4)])
    want = np.array([PROB[k] for k in _Geo.short_geoid_list])
    assert np.max(np.abs(frac - want)) < 0.02, f"spatial mix {frac} vs {want}"


def test_points_lie_inside_their_own_block():
    """A sampled user must land inside the block they were drawn from.

    This used to assert containment in a disc of the block's AREA, which is not
    the block: for a square block of side s that disc has radius s/sqrt(pi) =
    0.564 s against a half-side of 0.5 s, so it spills past every edge. Users
    leaked into neighbouring blocks and sometimes neighbouring districts, which
    lengthened tours -- and lengthened them by different amounts for different
    partitions, so it moved designs against each other rather than shifting
    everything equally. On the 5x5 synthetic grid it inflated provider cost by
    about 18%.

    The blocks here are unit squares, so the correct containment test is the
    square, not a disc around it.
    """
    s = sample_demand_scenarios(_Geo(), PROB, Lambda=40.0, n_scenarios=100, seed=5)
    half = 0.5   # unit-area square blocks
    cent = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    worst = 0.0
    for pts, idx in zip(s.scenarios, s.block_of):
        if not len(pts):
            continue
        d = np.abs(pts - cent[idx])
        worst = max(worst, float(d.max()))
    assert worst <= half + 1e-9, (
        f"user placed {worst:.4f} km from its block centre, outside the "
        f"{half:.4f} km half-side")


def test_jitter_fills_the_block_rather_than_hugging_the_centre():
    """Containment must not be bought by collapsing users onto the centroid.

    A sampler that returned the centroid every time would pass the test above
    and understate every tour.
    """
    s = sample_demand_scenarios(_Geo(), PROB, Lambda=200.0, n_scenarios=60, seed=6)
    cent = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    spread = []
    for pts, idx in zip(s.scenarios, s.block_of):
        if len(pts):
            spread.extend(np.abs(pts - cent[idx]).ravel().tolist())
    assert spread, "no points sampled"
    mean_off = float(np.mean(spread))
    # uniform on [-0.5, 0.5] has mean |offset| 0.25
    assert 0.18 < mean_off < 0.32, (
        f"mean offset {mean_off:.4f} is not consistent with filling the block")


def test_times_within_horizon_and_sorted():
    s = sample_demand_scenarios(_Geo(), PROB, Lambda=20.0, horizon_h=2.5,
                                n_scenarios=200, seed=11)
    for t, pts in zip(s.times, s.scenarios):
        assert len(t) == len(pts), "times/points length mismatch"
        if len(t):
            assert t.min() >= 0.0 and t.max() < 2.5, f"time out of horizon: {t.min()},{t.max()}"
            assert np.all(np.diff(t) >= 0), "times not sorted"


def test_window_subsets_correctly():
    """A window must return exactly the points arriving inside it."""
    s = sample_demand_scenarios(_Geo(), PROB, Lambda=40.0, horizon_h=4.0,
                                n_scenarios=60, seed=12)
    for i in range(len(s)):
        pts, blk = s.window(i, 1.0, 2.0)
        t = s.times[i]
        want = ((t >= 1.0) & (t < 2.0)).sum()
        assert len(pts) == want == len(blk), f"window {len(pts)} vs expected {want}"
    # windows must partition the horizon
    for i in range(len(s)):
        a = len(s.window(i, 0.0, 2.0)[0]); b = len(s.window(i, 2.0, 4.0)[0])
        assert a + b == len(s.scenarios[i]), "windows do not partition"


def test_window_count_scales_with_width():
    """Expected count in a window of width w is Lambda*w."""
    Lam, H, n = 30.0, 4.0, 1500
    s = sample_demand_scenarios(_Geo(), PROB, Lambda=Lam, horizon_h=H,
                                n_scenarios=n, seed=13)
    for w in (0.5, 1.0, 2.0):
        got = np.mean([len(s.window(i, 0.0, w)[0]) for i in range(len(s))])
        want = Lam * w
        assert abs(got - want) < 4 * math.sqrt(want / n) + 0.05, f"w={w}: {got:.3f} vs {want}"


def test_summarize_mean_and_se():
    rng = np.random.default_rng(0)
    x = rng.normal(10.0, 2.0, size=5000)
    e = summarize(x)
    assert abs(e.mean - 10.0) < 0.1, e.mean
    assert abs(e.se - 2.0 / math.sqrt(5000)) < 0.005, e.se
    lo, hi = e.ci95
    assert lo < 10.0 < hi


def test_separated_from():
    a = Estimate(10.0, 0.1, 100)
    b = Estimate(10.05, 0.1, 100)   # within noise
    c = Estimate(12.0, 0.1, 100)    # clearly apart
    assert not a.separated_from(b), "should not separate a 0.05 gap at se=0.1"
    assert a.separated_from(c), "should separate a 2.0 gap at se=0.1"


def test_paired_difference_beats_independent_under_crn():
    """The whole point of CRN: pairing shrinks SE(difference)."""
    rng = np.random.default_rng(11)
    # Shared demand variation must dominate the mode-specific effect for the
    # independent test to be fooled; that is exactly the regime CRN targets.
    shared = rng.normal(0.0, 30.0, size=400)      # demand variation, common to both
    a = 100.0 + shared + rng.normal(0, 0.5, 400)
    b =  98.0 + shared + rng.normal(0, 0.5, 400)  # true difference 2.0
    pair = paired_difference(a, b)
    ea, eb = summarize(a), summarize(b)
    pooled = math.sqrt(ea.se**2 + eb.se**2)
    assert abs(pair.mean - 2.0) < 0.2, f"paired mean {pair.mean}"
    assert pair.se < pooled / 5, (
        f"pairing should shrink SE a lot: paired {pair.se:.4f} vs pooled {pooled:.4f}")
    # the real difference is detectable when paired, and not when treated independently
    assert abs(pair.mean) > 2 * pair.se, "paired test should detect a true difference"
    assert not ea.separated_from(eb), "independent test should MISS it (that is the bug)"


def test_paired_difference_requires_matching_scenarios():
    try:
        paired_difference([1.0, 2.0, 3.0], [1.0, 2.0])
    except ValueError:
        return
    raise AssertionError("mismatched scenario counts should raise")


def test_separated_from_rejects_nan():
    try:
        summarize([]).separated_from(summarize([]))
    except ValueError:
        return
    raise AssertionError("two failed runs must not report as separated")


def test_horizon_invariant_catches_the_hct_bug():
    """The real defect: sim_time=3600 against cycles of 7588/8657/11263 s."""
    try:
        check_horizon_covers_cycles(3600, [7588, 8657, 11263], label="HCT FR")
    except InvariantError as e:
        assert "0.32" in str(e) or "covers only" in str(e), str(e)
        return
    raise AssertionError("invariant failed to catch the truncation bug")


def test_horizon_invariant_passes_when_adequate():
    check_horizon_covers_cycles(43200, [7588, 8657, 11263], label="HCT FR")


def test_served_and_throughput_invariants():
    check_all_demand_served(1000, 995)
    try:
        check_all_demand_served(1000, 450)
    except InvariantError:
        pass
    else:
        raise AssertionError("55% unserved should fail")
    check_throughput(90, Lambda=9.0, horizon_h=10.0)
    try:
        check_throughput(20, Lambda=9.0, horizon_h=10.0)
    except InvariantError:
        pass
    else:
        raise AssertionError("throughput 20 vs 90 should fail")


if __name__ == "__main__":
    print("CRN / MC error / invariants")
    for nm, fn in [
        ("same seed -> identical realisations", test_same_seed_identical_realisations),
        ("different seed -> differs", test_different_seed_differs),
        ("counts match Poisson(Lambda*H)", test_counts_match_poisson_mean),
        ("spatial mix follows prob_dict", test_spatial_distribution_follows_prob),
        ("points lie inside their own block", test_points_lie_inside_their_own_block),
        ("jitter fills the block", test_jitter_fills_the_block_rather_than_hugging_the_centre),
        ("times in horizon and sorted", test_times_within_horizon_and_sorted),
        ("window subsets correctly", test_window_subsets_correctly),
        ("window count scales with width", test_window_count_scales_with_width),
        ("summarize mean/se/ci", test_summarize_mean_and_se),
        ("separated_from vs noise", test_separated_from),
        ("paired difference beats independent", test_paired_difference_beats_independent_under_crn),
        ("paired difference needs matching n", test_paired_difference_requires_matching_scenarios),
        ("separated_from rejects NaN", test_separated_from_rejects_nan),
        ("horizon invariant catches HCT bug", test_horizon_invariant_catches_the_hct_bug),
        ("horizon invariant passes when ok", test_horizon_invariant_passes_when_adequate),
        ("served / throughput invariants", test_served_and_throughput_invariants),
    ]:
        check(nm, fn)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
