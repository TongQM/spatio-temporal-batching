from validate import *
from four import FourNN


def run_four():
    with (base / "roads_b4.csv").open() as f:
        source = list(csv.DictReader(f))
    rows = []
    for code in "ABCDE":
        data = np.load(base / "inputs" / f"{code}.npz")
        county = str(data["county"])
        cnt = data["count"]
        z = np.array([np.ones(len(cnt)), cnt, np.sqrt(cnt)])
        values = [r for r in source if r["county"] == county]
        p = np.repeat(
            [z[int(r["law"])] * ((int(r["mask"]) >> np.arange(len(cnt))) & 1) for r in values],
            16,
            axis=1,
        )
        model = FourNN(data["minutes"])
        model(p[0])
        tic = time.perf_counter()
        results = [model(x) for x in p]
        usec = 1.0e6 * (time.perf_counter() - tic) / len(p)
        errors = []
        for r, (ride, cycle) in zip(values, results):
            err = 60.0 * abs(ride - float(r["exact_min"]))
            assert err <= 60 * model.ride_bound + 1e-6
            errors.append(err)
            rows.append(
                [
                    county,
                    r["mask"],
                    r["law"],
                    r["exact_min"],
                    ride,
                    cycle,
                    err,
                    60 * model.ride_bound,
                ]
            )
        print(
            county,
            len(p),
            len(model.d) - 1,
            "sites; mean and max err (sec)",
            np.mean(errors),
            max(errors),
            "bound (sec)",
            model.ride_bound * 60,
            "time (ms)",
            usec / 1e3,
            flush=True,
        )
    with (root / "four_check.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "county mask law exact_ride_min analytical_ride_min analytical_cycle_min abs_err_sec bound_sec".split()
        )
        w.writerows(rows)
    e = np.asarray([r[-2] for r in rows])
    print(len(e), np.mean(e), np.quantile(e, 0.95), max(e), max(t[-1] for t in rows))


if __name__ == "__main__":
    run_four()
