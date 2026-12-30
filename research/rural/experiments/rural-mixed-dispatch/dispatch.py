"""Stationary comparison of global and local dispatch. Times are minutes.
Python with numpy/scipy. Output is exact policy evaluation, finite search over hybrids.
"""

import numpy as np
import csv
from scipy.special import gammaincc, gammainc
from scipy.optimize import brentq
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = 10.0
D = 14.0
TMAX = 20.0
W = 10.0
EPS = 0.05


def cdf(k, x):
    return np.where(k < 0, 0.0, gammaincc(np.maximum(1, k + 1), x))


def am(b, y):
    # E[min(b,1+Poisson(y))] for b>=1.
    return cdf(b - 2, y) + y * cdf(b - 3, y) + b * np.where(b == 1, 1.0, gammainc(b - 1, y))


def hybrid(l, b, t, d, cap=None):
    if cap is None:
        cap = W
    y = l * t
    z = l * cap
    m = am(b, y)
    tail = gammainc(b - 1, y)
    # E[B(B-1)] equals twice the arrival rate times the expected area
    # under the forming batch up to its release (Poisson compensator).
    fact2 = y * y * cdf(b - 4, y) + 2 * y * cdf(b - 3, y) + b * (b - 1) * tail
    form = fact2 / (2 * l * m)
    # P(single cluster) given B is 2**(1-B). Weight by B for a typical rider.
    pure = np.exp(-y / 2) * cdf(b - 2, y / 2) + 2.0 ** (1 - b) * tail
    purewt = (
        np.exp(-y / 2) * (cdf(b - 2, y / 2) + y / 2 * cdf(b - 3, y / 2)) + b * 2.0 ** (1 - b) * tail
    )
    ride = R + d / 2 * (1 - purewt / m)
    work = (2 * R + d * (1 - pure)) / m
    # For t>cap, a first arrival waits longer than cap iff fewer than b-1
    # further riders arrive in cap. Other arrivals s contribute when s<t-cap
    # and they plus the first and the remaining arrivals by s+cap total < b.
    exceed = np.where(t <= cap, 0.0, (cdf(b - 2, z) + am(b - 1, y) - am(b - 1, z)) / m)
    return work, m, form, ride, exceed, tail


def count(l, b, d):
    z = l * W
    form = (b - 1) / (2 * l)
    ride = R + d / 2 * (1 - 2.0 ** (1 - b))
    work = 2 * ride / b
    exceed = ((b - 1) * cdf(b - 2, z) - z * cdf(b - 3, z)) / b
    return work, b, form, ride, exceed, np.ones_like(b)


def periodic(l, d):
    hmax = W / (1 - EPS)

    # For d <= 2R, expected work per rider decreases with headway.
    def ride(h):
        return R + d / 2 * (1 - np.exp(-l * h / 2))

    h = hmax if hmax / 2 + ride(hmax) <= TMAX else brentq(lambda h: h / 2 + ride(h) - TMAX, 0, hmax)
    y = l * h
    q = -np.expm1(-y)
    work = ((2 * R - d) * q + 2 * d * (-np.expm1(-y / 2))) / y
    return h, (work, y / q, h / 2, ride(h), max(0.0, 1 - W / h), np.nan)


def timer(l, d):
    def result(t):
        y = l * t
        m = 1 + y
        form = t * (1 + y / 2) / m
        ride = R + d / 2 * (1 - np.exp(-y / 2) * (1 + y / 2) / m)
        work = (2 * R + d * (1 - np.exp(-y / 2))) / m
        exceed = 0 if t <= W else (1 + l * (t - W)) / m
        return work, m, form, ride, exceed, 0.0

    def residual(t):
        return sum(result(t)[2:4]) - TMAX

    hmax = max(W, W / (1 - EPS) - 1 / l)
    t = hmax if residual(hmax) <= 0 else brentq(residual, 0, hmax)
    return t, result(t)


def record(family, k, rate, b, t, v):
    work, m, form, ride, exceed, full = map(float, v)
    return dict(
        rate=rate,
        policy=family,
        k=k,
        b=b,
        minutes=t,
        trip_size=m,
        formation=form,
        ride=ride,
        total=form + ride,
        wait_exceeds_limit=exceed,
        full_prob=full,
        vehicle_minutes_per_hour=work * rate,
    )


def best(arr, b, t):
    work, m, form, ride, exceed, full = arr
    valid = (form + ride <= TMAX + 1.0e-9) & (exceed <= EPS + 1.0e-10)
    if not valid.any():
        return None
    i = np.unravel_index(np.argmin(np.where(valid, work, np.inf)), valid.shape)
    return (
        np.broadcast_to(b, valid.shape)[i],
        np.broadcast_to(t, valid.shape)[i],
        [a[i] for a in arr],
    )


def evaluate(rate, k, distance=D, step=0.05, limit=24):
    d = distance if k == 1 else 0.0
    l = rate / 60 / k
    h, v = periodic(l, d)
    rows = [record("periodic", k, rate, "", h, v)]
    t0, v0 = timer(l, d)
    rows.append(record("timer", k, rate, "", t0, v0))
    b = np.arange(1, max(3, int(1 + 2 * l * (TMAX - R)) + 3))
    rows.append(record("count", k, rate, *best(count(l, b, d), b, np.nan)))
    b = np.arange(2, limit + 1)[:, None]
    t = np.arange(step, 20.00001, step)[None, :]
    v = hybrid(l, b, t, d)
    choice = best(v, b, t)
    if choice:
        rows.append(record("hybrid", k, rate, *choice))
    return rows


def optimum(rows):
    return min(rows, key=lambda r: r["vehicle_minutes_per_hour"])


def calculate():
    records = []
    for distance in [10, 14]:
        for rate in range(1, 61):
            for k in [1, 2]:
                rows = evaluate(rate, k, distance)
                vals = hybrid(rate / (60 * k), 4, 10, distance if k == 1 else 0.0)
                rows.append(record("fixed_4_or_10", k, rate, 4, 10, vals))
                for row in rows:
                    ok = (
                        row["total"] <= TMAX + 1.0e-9 and row["wait_exceeds_limit"] <= EPS + 1.0e-10
                    )
                    records.append({"cross_minutes": distance, **row, "feasible": ok})
    return records


def plot(records):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": "#142C41",
            "axes.labelcolor": "#354B5B",
            "axes.edgecolor": "#B9C7CC",
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.top": False,
            "xtick.color": "#506578",
            "ytick.color": "#506578",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.65))
    fig.subplots_adjust(left=0.066, right=0.97, bottom=0.25, top=0.71, wspace=0.19)
    fig.text(
        0.047,
        0.905,
        "When does flexible dispatch make a second district worthwhile?",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.047,
        0.838,
        "Two equal clusters, each 10 min from the hub and 14 min apart. Both panels measure vehicle minutes saved per hour.",
        fontsize=11.5,
    )
    x = np.arange(1, 46)

    def J(families, k=0):
        return np.array(
            [
                min(
                    z["vehicle_minutes_per_hour"]
                    for z in records
                    if z["cross_minutes"] == 14
                    and z["feasible"]
                    and z["rate"] == i
                    and (not k or k == z["k"])
                    and z["policy"] in families
                )
                for i in x
            ]
        )

    ref = J(["count", "periodic"])
    blue = "#1364A5"
    rust = "#C35227"
    teal = "#008276"

    def series(ax, y, c, label, ls="-"):
        ax.plot(x, y, lw=2.6, color=c, label=label, ls=ls)

    a, b = axes
    for ax in axes:
        ax.set_xlim(1, 45)
        ax.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 45])
        ax.grid(axis="y", color="#EBEEF2")
        ax.axhline(0, c="#5D6F7A", lw=1.1)
        ax.set_xlabel("Regional arrivals per hour", labelpad=7)
        ax.tick_params(length=0, pad=6)
    a.set_title(
        "A    Savings vs. the better pure policy", loc="left", pad=26, weight="bold", fontsize=13
    )
    b.set_title(
        "B    Savings from splitting into two districts",
        loc="left",
        pad=26,
        weight="bold",
        fontsize=13,
    )
    a.text(
        0,
        1.047,
        "Each rule uses its less costly feasible district count.",
        transform=a.transAxes,
        fontsize=10.5,
    )
    b.text(
        0,
        1.047,
        "Positive values favor two districts. Negative values favor one.",
        transform=b.transAxes,
        fontsize=10.5,
    )
    series(a, ref - J(["fixed_4_or_10"]), rust, "4 riders or 10 min")
    series(a, ref - J(["timer"]), teal, "First-rider timer alone")
    a.set_ylim(-35, 55)
    a.set_yticks([-30, -15, 0, 15, 30, 45])
    a.legend(loc="upper left", frameon=False)
    a.annotate(
        "Fixed rule loses\nfrom 37/h",
        xy=(37, (ref - J(["fixed_4_or_10"]))[36]),
        xytext=(21, -24),
        color=rust,
        arrowprops=dict(arrowstyle="->", color=rust),
    )
    for policy, c, label, style in [
        ("periodic", blue, "Periodic", "-"),
        ("timer", teal, "First-rider timer alone", "-"),
        ("hybrid", rust, "Tuned count + timer", "--"),
    ]:
        y = J([policy], 1) - J([policy], 2)
        series(b, y, c, label, style)
        print(policy, "first K=2:", x[y > 0][0], "gap at 12:", round(y[11], 2))
    b.set_ylim(-23, 84)
    b.set_yticks([-20, 0, 20, 40, 60, 80])
    b.legend(loc="upper left", frameon=False, fontsize=10)
    for i, c, p, txt in [(6, teal, "timer", "6/h"), (24, blue, "periodic", "24/h")]:
        y = (J([p], 1) - J([p], 2))[i - 1]
        b.scatter(i, y, color=c, s=35, zorder=4)
        b.annotate(
            txt,
            (i, y),
            xytext=((-9, -24) if i == 6 else (0, -19)),
            textcoords="offset points",
            ha="center",
            weight="bold",
            color=c,
        )
    fig.text(
        0.047,
        0.102,
        "Pure policies use a fixed headway or fixed batch size. Timers start with the first rider. Tuned rules are chosen separately at each integer arrival rate.",
        size=9.4,
        color="#4F6374",
    )
    fig.text(
        0.047,
        0.054,
        "Passenger limits: mean formation + ride ≤ 20 min, 95th percentile of formation ≤ 10 min. Vehicles are immediately available, with no seat limit.",
        size=9.4,
        color="#4F6374",
    )
    fig.savefig(ROOT / "dispatch.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    records = calculate()
    with (ROOT / "comparison.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)
    plot(records)
