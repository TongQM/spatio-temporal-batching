"""Worst fixed-cut tour bound for whole-county continuous road demand.
Requires the sibling general-road-cut-validation folder, scipy, numpy, pandas, gurobipy.
Transport cost is W1 on a metric graph, not a matrix of midpoint distances.
"""

import sys, time, csv, json
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "general-road-cut-validation"))
from cuts import get, subdivide, load, evaluate
import numpy as np, scipy.sparse as sp
import gurobipy as gp


def incidence(tag):
    E, L, xy, G, mass, d, meta = get(tag)
    f, ell, Q, jj, t = subdivide(E, L, xy, d, mass)
    B, cap, a, c, _ = load(tag, 6)
    w = np.load(root.parent / "general-road-cut-validation" / f"{tag}-fit6.npz")["w"]
    assert len(w) == B.shape[1] and np.max(B @ w - cap) < 1e-9
    used = np.flatnonzero(w > 0)
    assert np.allclose(cap, ell)
    B = B[:, used]
    a = a[:, used]
    c = c[:, used]
    w = w[used]
    hit = B.toarray().astype(bool)
    flip = np.zeros_like(hit)
    for k in range(len(w)):
        ix = B.indices[B.indptr[k] : B.indptr[k + 1]]
        drift = 0.0
        for l in ix[np.argsort(-Q[0, ix], kind="stable")]:
            if drift <= 0:
                drift += Q[0, l]
            else:
                drift -= Q[0, l]
                flip[l, k] = True
    n = int(f.max()) + 1
    adj = [[] for _ in range(n)]
    for k, (i, j) in enumerate(f):
        adj[i].append((j, k))
        adj[j].append((i, k))
    nodes = np.zeros((n, len(w)), bool)
    q = [0]
    seen = {0}
    for i in q:
        for j, k in adj[i]:
            if j not in seen:
                seen.add(j)
                q.append(j)
                nodes[j] = nodes[i] ^ hit[k]
    assert len(seen) == n
    assert (hit == (nodes[f[:, 0]] ^ nodes[f[:, 1]])).all()
    inside = nodes[f[:, 0]] & nodes[f[:, 1]]
    roads = np.where(mass[1] > 0)[0]
    # Split pieces inherit proportional mass from their original road.
    J = sp.csr_matrix(
        (ell / np.r_[L, L[jj]], (np.r_[np.arange(len(E)), jj], np.arange(len(f)))),
        shape=(len(E), len(f)),
    )[roads]
    A = sp.csr_matrix(J @ (inside | (hit & flip))).T.tocsr()
    C = sp.csr_matrix(J @ (inside | (hit & ~flip))).T.tocsr()
    assert np.allclose(A @ mass[:, roads].T, a.T) and np.allclose(C @ mass[:, roads].T, c.T)
    return E, L, xy, mass[0, roads], roads, w, A, C, meta


def integrated(a, c, b):
    # value and derivatives of the sweep wrt its two endpoint hit probabilities
    g, h = np.polynomial.legendre.leggauss((b + 2) // 2)
    t = (g[:, None] + 1.0) / 2
    r = 1 - (1.0 - t) * a[None, :] - t * c[None, :]
    d = b * r ** (b - 1)
    return h @ (1 - r**b), h @ (d * (1.0 - t)), h @ (d * t)


def energy(mean, delta):
    # Integral of |mean + (t-1/2)*delta| from 0 to 1 and a subgradient
    s = np.clip(2.0 * mean / np.maximum(abs(delta), 1e-24), -1.0, 1.0)
    k = (1 - s * s) * np.sign(delta) / 4
    return s * mean + k * delta, s, k


def run(tag="E", eps=1.0, b=4, tol=0.001, verbose=True):
    start = time.perf_counter()
    E, L, xy, hat, roads, w, A, C, meta = incidence(tag)
    ne, n, nr, k = len(E), len(xy), len(roads), len(w)
    U = sp.csr_matrix((np.ones(ne), (E[:, 0], np.arange(ne))), shape=(n, ne))
    V = sp.csr_matrix((np.ones(ne), (E[:, 1], np.arange(ne))), shape=(n, ne))
    B = U - V
    P = (U + V) * 0.5
    a = A @ hat
    c = C @ hat
    nominal = evaluate(a, c, b) @ w
    assert np.allclose(nominal, integrated(a, c, b)[0] @ w)
    setup = time.perf_counter() - start
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    m = gp.Model(env=env)
    m.Params.Method = 1
    m.Params.Threads = 1
    m.Params.FeasibilityTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    m.Params.NumericFocus = 1
    p = m.addMVar(nr, lb=0, ub=1, name="p")
    delta = m.addMVar(ne, lb=-1, ub=1, name="delta")
    flow = m.addMVar(ne, lb=-gp.GRB.INFINITY, name="flow")
    charge = m.addMVar(ne, lb=0, name="charge")
    sel = sp.csr_matrix((np.ones(nr), (roads, np.arange(nr))), shape=(ne, nr))
    m.addConstr(delta == sel @ p - sel @ hat)
    m.addConstr(p.sum() == 1)
    m.addConstr(B @ flow == P @ delta)
    m.addConstr(charge >= flow)
    m.addConstr(charge >= -flow)
    m.addConstr(charge >= 0.25 * delta)
    m.addConstr(charge >= -0.25 * delta)
    m.addConstr(L @ charge <= eps)
    x = m.addMVar(k, lb=0, ub=1, name="a")
    y = m.addMVar(k, lb=0, ub=1, name="c")
    z = m.addMVar(k, lb=0, ub=2, name="gain")
    m.addConstr(x == A @ p)
    m.addConstr(y == C @ p)
    m.setObjective(w @ z, gp.GRB.MAXIMIZE)
    lower = nominal
    arg = hat.copy()
    upper = float("inf")
    incr = []
    solve = 0.0

    def tangent(inds, a, c):
        val, h, j = integrated(a, c, b)
        m.addConstr(z[inds] <= h * x[inds] + j * y[inds] + (val - h * a - j * c))

    tangent(np.arange(k), a, c)
    bestflow = np.zeros(ne)
    for it in range(100):
        m.optimize()
        assert m.status == gp.GRB.OPTIMAL, m.status
        solve += m.Runtime
        upper = min(upper, m.ObjVal)
        xx = p.X
        ff = flow.X
        dd = delta.X
        true, s, q = energy(ff, dd)
        cost = L @ true
        fac = min(1.0, eps / max(cost, 1.0e-14))
        candidate = hat + (xx - hat) * fac
        trueobj = evaluate(A @ candidate, C @ candidate, b) @ w
        if trueobj > lower:
            lower = trueobj
            arg = candidate
            bestflow = ff * fac
        inds = np.flatnonzero(w * (z.X - evaluate(x.X, y.X, b)) > 1.0e-9)
        bad = np.flatnonzero(L * (true - charge.X) > 1.0e-10)
        incr.append((it, lower, upper, len(inds), len(bad), cost, solve))
        if verbose:
            print(
                tag,
                it,
                "[%0.7f,%0.7f]" % (lower, upper),
                len(inds),
                len(bad),
                round(cost, 6),
                round(solve, 3),
                flush=True,
            )
        assert upper > lower - 1e-5
        if upper - lower < tol:
            break
        if len(inds):
            tangent(inds, x.X[inds], y.X[inds])
        if len(bad):
            m.addConstr(charge[bad] >= s[bad] * flow[bad] + q[bad] * delta[bad])
    diff = sel @ (arg - hat)
    assert abs(B @ bestflow - P @ diff).max() < 1.0e-7
    assert min(arg) > -1.0e-8 and abs(sum(arg) - 1) < 1.0e-7
    actual = L @ energy(bestflow, diff)[0]
    assert actual <= eps + 1e-6 and lower <= nominal + 2.0 * eps * b + 1.0e-6
    assert abs(evaluate(A @ arg, C @ arg, b) @ w - lower) < 1e-7
    report = dict(
        county=meta["county"],
        roads=nr,
        all_edges=ne,
        vertices=n,
        positive_cuts=k,
        eps=eps,
        b=b,
        nominal=nominal,
        lower=lower,
        upper=upper,
        gap=upper - lower,
        flow_cost=actual,
        iterations=it + 1,
        solver_seconds=solve,
        incidence_seconds=setup,
        wall_seconds=time.perf_counter() - start,
        mass_to_previously_empty_chains=float(arg[hat == 0].sum()),
        total_variation=float(abs(hat - arg).sum() / 2),
    )
    print(report, flush=True)
    name = f"{tag}-b{b}-eps{eps:g}"
    (root / (name + ".json")).write_text(json.dumps(report, indent=2))
    with (root / (name + "-distribution.csv")).open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["chain_id", "miles", "nominal_probability", "adversarial_probability"])
        writer.writerows(zip(roads, L[roads], hat, arg))
    np.savez_compressed(
        root / (name + "-flow.npz"), flow=bestflow, masses=arg, roads=roads, nominal=hat
    )
    m.dispose()
    env.dispose()
    return report


if __name__ == "__main__":
    run(
        *([sys.argv[1]] if len(sys.argv) > 1 else []),
        eps=float(sys.argv[2]) if len(sys.argv) > 2 else 1.0,
    )
