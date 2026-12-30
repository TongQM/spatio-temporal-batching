from cuts import *


def run(tag, extra=0, method="highs", new=True):
    path = root / f"{tag}-cuts{extra}.npz"
    if not path.exists():
        generate(tag, extra)
    B, L, a, c, mode = load(tag, extra)

    def calc(ps, b):
        H = evaluate(a[ps], c[ps], b)
        w, dt = fit(B, L, H, method)
        print(
            tag,
            extra,
            method,
            ps,
            b,
            "objective",
            (w @ H).round(5),
            "nactive",
            sum(w > 0),
            "seconds",
            round(dt, 2),
            flush=True,
        )
        return w, dt

    output = root / f"{tag}-fit{extra}.npz"
    if new or not output.exists():
        w, dt = calc(0, 4)
        np.savez_compressed(output, w=w, dt=dt)
    else:
        w = np.load(output)["w"]
    rows = pd.read_csv(root / f"{tag}-ref.csv")
    rows["fixed"] = np.array(
        [w @ evaluate(a[laws.index(x.law)], c[laws.index(x.law)], x.b) for x in rows.itertuples()]
    )
    rows["fixed_pct"] = 100 * (1 - rows.fixed / rows.reference)
    rows.to_csv(root / f"{tag}-test{extra}.csv", index=False)


if __name__ == "__main__":
    for t in sys.argv[1]:
        run(t, int(sys.argv[2]), sys.argv[3])
