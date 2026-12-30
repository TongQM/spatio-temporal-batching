"""Fixed-count in-vehicle time. Inputs are probability masses; units are minutes."""

from pathlib import Path
from itertools import combinations_with_replacement
from math import factorial, comb
import numpy as np

ROOT = Path(__file__).resolve().parent


def compositions(m, b):
    """Rows are sorted zero-based labels. Symmetric conditional kernels only."""
    return np.array(list(combinations_with_replacement(range(m), b)), dtype=np.int16)


class RideKernel:
    """Multinomial expansion using conditional expected rider minutes, no road calls."""

    def __init__(self, m, labels, coeff):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.m = m
        self.b = self.labels.shape[1]
        self.coeff = np.asarray(coeff, dtype=float)
        if self.labels.shape[0] != comb(m + self.b - 1, self.b) or len(self.coeff) != len(
            self.labels
        ):
            raise ValueError("incomplete kernel")
        n = np.stack([(self.labels == i).sum(axis=1) for i in range(m)], axis=1)
        fac = np.array([factorial(i) for i in range(self.b + 1)], dtype=float)
        self.mult = fac[self.b] / np.prod(fac[n], axis=1)
        self.weights = self.coeff * self.mult

    def _probability(self, mass):
        x = np.asarray(mass, dtype=float)
        t = x.sum()
        if x.shape != (self.m,) or not np.all(np.isfinite(x)) or t <= 0 or np.any(x < 0):
            raise ValueError("supply nonnegative block masses of positive sum")
        return x / t, t

    def __call__(self, mass):
        """Set masses outside the candidate district to zero."""
        p, _ = self._probability(mass)
        return float(self.weights @ np.prod(p[self.labels], axis=1))

    def value_gradient(self, mass):
        """Derivative w.r.t. unnormalized district masses, also at zero components."""
        p, t = self._probability(mass)
        z = p[self.labels]
        value = float(self.weights @ z.prod(axis=1))
        g = np.zeros(self.m)
        for j in range(self.b):
            terms = self.weights * np.delete(z, j, axis=1).prod(axis=1)
            g += np.bincount(self.labels[:, j], weights=terms, minlength=self.m)
        return value, (g - self.b * value) / t


def load_road(code, b, exact=False):
    """Codes A-E and b=1..8. Exact option for b<=4 on the 16-site/block panels."""
    if b not in range(1, 9) or code not in list("ABCDE"):
        raise ValueError("code A-E and integer b from 1 to 8")
    if exact and b > 4:
        raise ValueError("Exact tables are provided only for b<=4")
    with np.load(ROOT / "tables" / f"{code}.npz") as z:
        m = len(z["names"])
        c = z["exact4" if exact and b == 4 else "c" + str(b)]
        return RideKernel(m, compositions(m, b), c)


def road_metadata(code):
    with np.load(ROOT / "tables" / f"{code}.npz") as z:
        return str(z["county"]), list(z["names"]), int(z["hub"])


def rectangles(alpha, d, w=2.0, rule="nn"):
    """4 riders. Interpolated continuous example on d=2..18, w=2, or pure clusters.
    nn: nearest neighbor. cycle: minimum closed route with random direction.
    """
    if not (0 <= alpha <= 1 and 2 <= d <= 18) or rule not in ("nn", "cycle"):
        raise ValueError("invalid geometry or rule")
    with np.load(ROOT / "tables" / "rectangles.npz") as z:
        if w == 2:
            c = np.array([np.interp(d, z["distance"], row) for row in z[rule]])
            return sum(comb(4, j) * alpha**j * (1 - alpha) ** (4 - j) * v for j, v in enumerate(c))
        if alpha != 1 or not 0.5 <= w <= min(d, 20 - d):
            raise ValueError("variable width only for pure clusters at admissible (w,d)")
        # Each d knot uses the same fraction of its admissible width range.
        f = (w - 0.5) / (min(d, 20 - d) - 0.5)
        return np.interp(
            d, z["distance"], [np.interp(f, z["fraction"], col) for col in z[rule + "_width"].T]
        )
