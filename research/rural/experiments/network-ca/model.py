"""Deterministic expected tour models. Lengths in miles, depot index 0."""

from pathlib import Path
import numpy as np, json
from scipy.optimize import linprog
from itertools import combinations

ROOT = Path(__file__).resolve().parent


def panels():
    return json.loads((ROOT / "panels.json").read_text())


def make_arrays(case):
    return (
        np.array(case["dist_mi"]),
        np.array([z["length_mi"] for z in case["roads"]]),
        np.array([z["n_sites"] for z in case["roads"]], float),
    )


def incidence(n):
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float)


def occ(p, b):
    return 1 - np.clip(1 - p, 0.0, 1.0) ** b


def local(p, b, ell):
    # A uniform position on each chosen pendant road. Stable geometric sum.
    t = np.clip(1 - p, 0.0, 1.0)
    return 2 * (1 - sum(t**k for k in range(b + 1)) / (b + 1)) @ ell


def exact_table(d):
    """All subset closed tour lengths by Bellman-Held-Karp."""
    n = len(d) - 1
    dp = np.full((1 << n, n), np.inf)
    for j in range(n):
        dp[1 << j, j] = d[0, j + 1]
    for S in range(1, 1 << n):
        if S & (S - 1):
            a = S
            while a:
                k = a & -a
                j = k.bit_length() - 1
                dp[S, j] = np.min(dp[S ^ k] + d[1:, j + 1])
                a ^= k
    T = (dp + d[1:, 0]).min(1)
    T[0] = 0.0
    return T


def mobius(T):
    # T(S) = sum_A w(A) 1{A intersects S}
    w = T[-1] - T[::-1].copy()
    h = 1
    while h < len(w):
        Y = w.reshape(-1, 2 * h)
        Y[:, h:] -= Y[:, :h]
        h *= 2
    return w


def cases(n, cnt):
    u = np.array([np.ones(n), np.sqrt(cnt), cnt])
    v = incidence(n)[1:]
    P = np.vstack([v * t for t in u])
    return P / P.sum(1)[:, None]


def ballfamily(d, mode="large"):
    n = len(d) - 1
    groups = set()

    def push(v):
        if v[0]:
            v = ~v
        if np.any(v):
            groups.add(bytes(v[1:]))

    def query(t):
        for v in np.unique(np.round(t, 8))[:-1]:
            push(t < v + 1e-9)

    for i in range(n + 1):
        query(d[i])
    for i, j in combinations(range(n + 1), 2):
        t = d[i] - d[j]
        push(t < 0)
        push(t <= 0)
        if mode == "large":
            query(t)
    return np.array([np.frombuffer(z, dtype=bool) for z in sorted(groups)], float)


def fit(d, ref_b=4, ref_p=None):
    """Pack cuts using only terminal-to-terminal distances. No reference TSP labels."""
    A = ballfamily(d)
    n = len(d) - 1
    if ref_p is None:
        ref_p = np.ones(n) / n
    M = np.vstack((np.zeros(len(A)), A.T))
    ii, jj = np.triu_indices(n + 1, 1)
    B = abs(M[ii] - M[jj])
    dist = d[ii, jj]
    res = linprog(-occ(A @ ref_p, ref_b), A_ub=B, b_ub=dist, bounds=(0, None), method="highs")
    if not res.success:
        raise ValueError(res.message)
    w = np.maximum(res.x, 0.0)
    # Rescale tiny numerical feasibility errors downwards.
    w /= max(1.0, np.max((B @ w) / dist))
    assert (B @ w <= dist + 1e-8).all()
    return A[w > 1e-10], 2 * w[w > 1e-10]


def evaluate(mass, b, ell, basis):
    p = np.asarray(mass, dtype=float)
    if (p < 0).any() or np.any(p.sum(-1) <= 0) or int(b) != b or b < 1:
        raise ValueError("positive masses and integer b required")
    p = p / p.sum(-1, keepdims=True)
    A, w = basis
    return local(p, b, ell) + occ(p @ A.T, b) @ w


def reference(d):
    return incidence(len(d) - 1), mobius(exact_table(d))


def first_two(d, p):
    """Exact expected core cycle lengths for b=1 and b=2. Excludes local road excursions."""
    t = 2 * (p @ d[0, 1:])
    return t, t + ((p @ d[1:, 1:]) * p).sum(-1)
