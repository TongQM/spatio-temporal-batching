from time import perf_counter
from statistics import median
import numpy as np
from tree_model import tree_means
from analytic_rides import AnalyticRide
from four import FourNN


def measure(f, times):
    f()
    samples = []
    for _ in range(5):
        t = perf_counter()
        for j in range(times):
            f()
        samples.append(1000 * (perf_counter() - t) / times)
    return median(samples)


if __name__ == "__main__":
    for n in (1000, 10000, 50000):
        v = np.arange(n + 1)
        par = (v - 1) // 2
        cost = 1.0 + v % 7
        cost[0] = 0.0
        p = v % 11 + 1.0
        p[0] = 0.0
        p /= p.sum()
        print(
            "Tree", n, measure(lambda: tree_means(par, cost, p, 8), max(1, 10000 // n)), flush=True
        )
    for n in (100, 250, 500):
        v = np.arange(n + 1)
        x = np.stack([np.sin(v * 0.61) * v / n, np.cos(v * 0.61) * v / n], axis=1)
        D = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
        p = np.arange(1, n + 1) % 11 + 1.0
        m = AnalyticRide(D, False)
        q = FourNN(D)
        print(
            "Ordered, four NN",
            n,
            measure(lambda: m(p, 8), 20),
            measure(lambda: q(p), max(1, 500 // n)),
            flush=True,
        )
