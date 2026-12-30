# Analytical passenger ride times

The three evaluators require only the road geometry, masses and policy parameters. None needs route samples or a batch composition table. All return times in the input units. Zero mass can exclude an entire block without deleting roads used by other riders.

## Models

- tree_model.py calculates exact ride and cycle means on a symmetric rooted tree. Nodes are numbered from 0 with parents first. Children use ascending node ID by default. Optional ordering by branch cost per unit of demand is optimal for a fixed law among predetermined depth-first orders. A separate return value gives the expectation under random child order. The queue function supplies a bound, with a second moment or an upper bound for that moment.
- analytic_rides.py computes ordered shortcut or first-stop reordering means on a directed matrix. The fixed order is exact for that rule. One reordering coincides with repeated nearest-neighbor decisions through three riders. The adaptive evaluator stores up to cubic many time differences. The fixed version uses quadratic space.
- four.py evaluates four-rider nearest-neighbor service. The skew residual bounds the only approximation. Times between distinct destinations must be positive after coalescing. Identical sites may have multiple riders. Ties use site index. This module has quadratic space and cubic evaluation time.

Requires NumPy and Numba. Example from this directory:

    from tree_model import tree_means
    ride, cycle, visit, random_ride = tree_means([-1,0,0], [0,10,15], [0,.6,.4], b=4)
    import numpy as np
    from four import FourNN
    from analytic_rides import AnalyticRide
    a = np.load("../average-ride/inputs/D.npz")
    p = np.repeat(a["count"], 16)
    nn = FourNN(a["minutes"])
    ride4, cycle4 = nn(p)
    print(ride4, nn.ride_bound)
    fixed = AnalyticRide(a["minutes"], adaptive=False)
    print(fixed(p, 8))

## Independent checks

The small deterministic tests are self-contained. Run `build_roads.py` and `check_roads.py` in [average-ride](../average-ride/) before the comparisons to generate the required `roads_b4.csv`.

    python test_analytical.py
    python check_four.py
    python validate.py
    python scale.py

The tests exhaust tiny deterministic laws solely to check the formulas. The two comparison scripts regenerate four_check.csv and comparison.csv using the earlier study's archived nearest-neighbor expectations. The timings vary by machine and exclude preprocessing.

## Inputs and limits

The five input panels live in `../average-ride/inputs/`. Each matrix is in minutes with the depot first, then 16 equal-weight sites per block. Law 0 uses equal block mass, law 1 uses site counts and law 2 uses their square roots, each restricted to the specified subset. The matrices assume 30 mph, hypothetical demand and zero dwell. The county results test page 3, not the fit of a tree. Original project methods are copied as address-sources.md and road-sources.md. Relative paths in those two files refer to the original project.

Roads © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL. Locations come from the USDOT National Address Database and [Overture Maps](https://overturemaps.org/).
