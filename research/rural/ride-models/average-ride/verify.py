"""Independent small checks of interval-free set partitioning and sample outputs."""

import numpy as np
from ride_kernel import ROOT, load_road
from joint_check import dp
from itertools import product
from functools import lru_cache
import csv


def test_dp():
    rng = np.random.default_rng(1203)
    for m in range(1, 7):
        for V in (1, 2, 3, 4):
            z = rng.random((2**m, V + 1, 5)) * 80
            z[rng.random(z.shape) < 0.15] = np.inf
            z[0, :, :] = np.inf
            z[:, 0, :] = np.inf
            z[:, :, 0] = np.inf
            ans, picks = dp(z, V)
            best = np.inf
            for labels in product(range(V), repeat=m):
                if set(labels) != set(range(1 + max(labels))):
                    continue
                k = max(labels) + 1
                masks = [sum(1 << j for j, a in enumerate(labels) if a == i) for i in range(k)]
                for vec in product(range(1, V - k + 2), repeat=k):
                    if sum(vec) > V:
                        continue
                    best = min(best, max(min(z[j, v]) for j, v in zip(masks, vec)))
            assert best == ans
            if best < np.inf:
                assert sum(picks[:, 0]) == 2**m - 1 and sum(picks[:, 1]) <= V
                assert max(z[tuple(t)] for t in picks) == best
    print("24 subset optimization checks passed.")


def test_reports():
    with (ROOT / "joint_check.csv").open() as f:
        r = list(csv.DictReader(f))
    assert len(r) == 15 and all(
        x["lazy_design"] == x["full_design"]
        and abs(float(x["lazy_min"]) - float(x["full_min"])) < 1e-8
        for x in r
    )
    assert [
        sum(int(x[j]) for x in r)
        for j in ["feasible_options", "refined_direct", "refined_pair", "refined_options"]
    ] == [30184, 712, 608, 522]
    with (ROOT / "roads_b4.csv").open() as f:
        errors = [float(x["abs_error_min"]) for x in csv.DictReader(f)]
    assert len(errors) == 10833 and abs(np.mean(errors) * 60 - 0.0702) < 0.0001
    for c in "ABCDE":
        k = load_road(c, 4)
        assert np.max(abs(load_road(c, 4, True).coeff - k.coeff)) * 60 < 7.34
        w = np.arange(k.m, dtype=float)
        assert abs(k(w) - k(w * 21)) < 1.0e-9
        value, g = k.value_gradient(w)
        assert np.isclose((k(w + 1e-6 * np.eye(k.m)[0]) - value) / 1e-6, g[0], atol=1e-5)
    print("All reported solution checks and coefficient bounds passed.")


if __name__ == "__main__":
    test_dp()
    test_reports()
