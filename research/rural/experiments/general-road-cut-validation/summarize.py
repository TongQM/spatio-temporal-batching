"""Check all stored LP solutions and report lower bound shortfalls in percentage points."""

from cuts import *


def pool():
    results = []
    network = []
    diag = []
    for tag in "ABCDE":
        rows = pd.read_csv(root / f"{tag}-ref.csv")
        E, L, xy, G, m, d, meta = get(tag)
        assert (m[0] > 0).sum() == meta["with_sites"]
        fr = farthest(E, L, d, m)
        for extra in [0, 6]:
            B, cap, a, c, mode = load(tag, extra)
            w = np.load(root / f"{tag}-fit{extra}.npz")["w"]
            assert (B @ w - cap).max() < 1e-8 and min(w) >= 0
            meta[f"cuts_{extra}"] = len(w)
            meta[f"nonzero_{extra}"] = int((w > 1e-11).sum())
            for k, row in rows.iterrows():
                j = laws.index(row.law)
                assert abs(row.radial - fr[row.b][j]) < 1e-7
                h = evaluate(a[j], c[j], row.b)
                bound = w @ h
                rows.loc[k, "base" if extra == 0 else "fixed"] = bound
                if extra:
                    refit = root / f"{tag}-refit6-{j}-{row.b}.npz"
                    if refit.exists():
                        y = np.load(refit)["w"]
                        assert len(y) == B.shape[1] and (B @ y - cap).max() < 1e-8 and min(y) >= 0
                        assert y @ h >= bound - 1e-6
                        rows.loc[k, "refit"] = y @ h
                    if j == 0 and row.b == 4:
                        rows.loc[k, "refit"] = bound
        rows["region"] = tag
        for key in ["base", "fixed", "refit", "radial"]:
            rows[key + "_pct"] = 100 * (1 - rows[key] / rows.reference)
            assert rows[key + "_pct"].min() > -0.001
        rows["pct_lo"] = 100 * (1.0 - rows.fixed / (rows.reference - 1.96 * rows.se))
        rows["pct_hi"] = 100 * (1.0 - rows.fixed / (rows.reference + 1.96 * rows.se))
        rows["miss_mi"] = rows.reference - rows.fixed
        rows["refit_gain_pp"] = rows.fixed_pct - rows.refit_pct
        rows["miles_lo"] = rows.reference - 1.96 * rows.se
        rows["miles_hi"] = rows.reference + 1.96 * rows.se
        results.append(rows)
        network.append(meta)
    r = pd.concat(results, ignore_index=True)
    r.to_csv(root / "results.csv", index=False)
    pd.DataFrame(network).to_csv(root / "networks.csv", index=False)
    p = pd.concat([pd.read_csv(root / f"{t}-physical.csv") for t in "abcde"], ignore_index=True)
    p.to_csv(root / "sensitivity.csv", index=False)
    assert len(r) == 100 and r.refit.notna().sum() == 35
    print(
        r.query('b==4 and law=="Sites"')[
            ["county", "reference", "fixed", "miss_mi", "base_pct", "fixed_pct", "pct_lo", "pct_hi"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        r.query("b>1")
        .groupby(["law", "b"])[["fixed_pct", "refit_pct", "refit_gain_pp"]]
        .mean()
        .round(3)
        .to_string()
    )
    print(
        r.query('b==4 and law=="Uniform"')[["county", "fixed_pct", "refit_pct"]]
        .round(3)
        .to_string(index=False)
    )
    print("confidence half widths", (r.pct_hi - r.pct_lo).max() / 2, "n", r.query("b>=2").n.sum())
    print("max gain with changing batch only", r.query('law=="Sites"').refit_gain_pp.max())
    if all((root / f"{t}-decomp.csv").exists() for t in "ABCDE"):
        q = pd.concat([pd.read_csv(root / f"{t}-decomp.csv") for t in "ABCDE"], ignore_index=True)
        q.to_csv(root / "decomposition.csv", index=False)
        print(q.groupby("b")[["metric_pp", "recross_pp"]].mean())
        print(
            q.query("b==4")[["county", "metric_pp", "recross_pp"]].round(3).to_string(index=False)
        )


if __name__ == "__main__":
    pool()
