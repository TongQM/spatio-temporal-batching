"""Measure the two inequalities in the geographic cut argument separately."""

from cuts import *
from reference import tours
from numba import njit


@njit(cache=True)
def paired(g, u, w, P, flip):
    # Conditional on the batch, integrate over t in each swept cut.
    n, b = g.shape
    out = np.zeros((n, 2))
    for r in range(n):
        for k in range(len(w)):
            prev = 0.0
            span = 0.0
            up = 0.0
            down = 0.0
            for j in range(b):
                edge = g[r, j]
                left = P[edge, k, 0]
                right = P[edge, k, 1]
                prob = left + u[r, j] * (right - left)
                sign = flip[edge, k]
                if sign:
                    down = max(prob, down)
                    z = -prob
                else:
                    up = max(prob, up)
                    z = prob
                if prev * z >= 0:
                    span += abs(abs(prev) - abs(z))
                else:
                    sm = abs(prev) + abs(z)
                    span += min(sm, 2.0 - sm)
                prev = z
            out[r, 0] += w[k] * (span + abs(prev))
            out[r, 1] += 2 * w[k] * min(1.0, up + down)
    return out


def diagnose(tag, N=16384):
    E, L, xy, G, mass, d, meta = get(tag)
    f, ell, Q, jj, t = subdivide(E, L, xy, d, mass)
    B, cap, a, c, _ = load(tag, 6)
    w = np.load(root / f"{tag}-fit6.npz")["w"]
    assert len(w) == B.shape[1] and np.max(B @ w - cap) < 1e-9
    used = np.where(w > 1e-11)[0]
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
    # Recover node memberships by parity of boundary crossings on any depot path.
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
    assert np.allclose(Q[0] @ ((nodes[f[:, 0]] & nodes[f[:, 1]]) | (hit & flip)), a[0])
    assert np.allclose(Q[0] @ ((nodes[f[:, 0]] & nodes[f[:, 1]]) | (hit & ~flip)), c[0])
    P = np.stack([nodes[f[:, 0]], nodes[f[:, 1]]], axis=2).astype(np.int8)
    del hit, nodes, B
    ix = np.unique(np.r_[0, E[mass[0] > 0].ravel()])
    F = np.full(len(xy), -1, np.int64)
    F[ix] = np.arange(len(ix))
    D = np.empty((len(ix), len(ix)))
    for k in range(0, len(ix), 128):
        D[k : k + 128] = dijkstra(G, indices=ix[k : k + 128])[:, ix]
    new = np.full(len(L), -1)
    new[jj] = np.arange(len(jj)) + len(L)
    share = np.ones(len(L))
    share[jj] = t
    out = []
    for b in [2, 4, 8]:
        rng = np.random.default_rng(2400 + ord(tag) * 10 + b)
        g = rng.choice(len(L), (N, b), p=mass[0])
        u = rng.random((N, b))
        R = tours(E, L, F, D, d[ix], g, u, True)
        order = R[:, 2:].astype(int)
        g = np.take_along_axis(g, order, axis=1)
        u = np.take_along_axis(u, order, axis=1)
        right = u > share[g]
        up = np.where(right, (u - share[g]) / np.maximum(1.0 - share[g], 1.0e-12), u / share[g])
        gp = np.where(right, new[g], g)
        assert (gp >= 0).all()
        dd, hh = paired(gp, up, w, P, flip).T
        route = R[:, 0]
        assert (route - dd).min() > -1e-7 and (dd - hh).min() > -1e-7
        if b == 2:
            assert np.abs(dd - hh).max() < 1.0e-7
        assert abs(hh.mean() - evaluate(a[0], c[0], b) @ w) < 5 * hh.std() / np.sqrt(N)
        loss1 = route - dd
        loss2 = dd - hh
        out.append(
            dict(
                county=meta["county"],
                b=b,
                n=N,
                exact=route.mean(),
                induced=dd.mean(),
                hit=hh.mean(),
                metric_pp=100 * loss1.mean() / route.mean(),
                recross_pp=100 * loss2.mean() / route.mean(),
                metric_se_miles=loss1.std(ddof=1) / np.sqrt(N),
                recross_se_miles=loss2.std(ddof=1) / np.sqrt(N),
            )
        )
        print(tag, b, out[-1]["metric_pp"], out[-1]["recross_pp"], flush=True)
    pd.DataFrame(out).to_csv(root / f"{tag}-decomp.csv", index=False)


if __name__ == "__main__":
    for tag in sys.argv[1:] or "EABCD":
        diagnose(tag)
